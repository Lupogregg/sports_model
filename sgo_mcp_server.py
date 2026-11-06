"""MCP server exposing Sports Game Odds tools to Claude (Claude Code, Claude Desktop, etc.).

Runs over stdio. Registered for Claude Code in .mcp.json.
"""

import pandas as pd
from mcp.server.mcpserver import MCPServer

import sgo_client as sgo

mcp = MCPServer(
    "sports-game-odds",
    instructions=(
        "Tools for live sports betting odds from Sports Game Odds. League IDs are "
        "uppercase (e.g. NBA, NFL, MLB, NHL, EPL). Use list_sports to discover sports."
    ),
)


@mcp.tool()
def list_sports() -> str:
    """List sports available from Sports Game Odds."""
    try:
        sports = sgo.get_sports()
    except sgo.SGOError as e:
        return str(e)
    if not sports:
        return "No sports returned."
    df = pd.DataFrame(sports)
    cols = [c for c in ("sportID", "name", "enabled") if c in df.columns]
    return df[cols or df.columns].to_string(index=False)


@mcp.tool()
def fetch_high_conviction_odds(
    league_id: str = "NBA",
    min_probability: float = 80.0,
    max_events: int = 25,
    max_rows: int = 100,
    include_alt_lines: bool = False,
) -> str:
    """
    Fetch upcoming odds for a league and return outcomes whose fair (no-vig)
    win probability is at least `min_probability` percent.

    Main lines: fair probability comes from SGO's `fairOdds` (bookmaker margin
    removed); Book Odds is the consensus price.

    Alt lines (include_alt_lines=True): SGO gives no fair odds for these, so each
    book's alt price is de-vigged against the opposing side at the same line and
    book, and the median across books is used. One-sided alt lines are skipped.
    Book Odds is the best price available across books.

    EV (%) = fair probability x best decimal price - 1. High-probability lines
    are common and usually negative EV; EV > 0 is the column that signals value.

    Args:
        league_id: League identifier, e.g. 'NBA', 'NFL', 'EPL'.
        min_probability: Minimum fair probability in percent (default 80).
        max_events: Maximum number of upcoming events to scan (default 25).
        max_rows: Maximum number of rows to return, highest probability first.
        include_alt_lines: Also scan alternate spreads/totals/prop lines.
    """
    try:
        events = sgo.get_upcoming_events(
            league_id, max_events=max_events, include_alt_lines=include_alt_lines
        )
    except sgo.SGOError as e:
        return str(e)

    def row(match, odd, source, line, fair_prob, odds, book, n_books):
        dec = sgo.american_to_decimal(odds)
        return {
            "Match": match,
            "Market": odd.get("marketName") or odd.get("statID"),
            "Side": odd.get("sideID"),
            "Entity": odd.get("statEntityID"),
            "Source": source,
            "Line": line,
            "Book Odds": odds,
            "Book": book,
            "Fair Prob (%)": round(fair_prob * 100, 2),
            "Book Implied (%)": round(100 / dec, 2) if dec else None,
            "EV (%)": round((fair_prob * dec - 1) * 100, 2) if dec else None,
            "Books": n_books,
        }

    rows = []
    for event in events:
        match = sgo.match_name(event)
        for odd in sgo.iter_open_odds(event):
            fair_dec = sgo.american_to_decimal(odd.get("fairOdds"))
            if fair_dec and 100 / fair_dec >= min_probability:
                rows.append(row(
                    match, odd, "main",
                    odd.get("bookOverUnder") or odd.get("bookSpread") or "",
                    1 / fair_dec, odd.get("bookOdds"), "consensus",
                    len(odd.get("byBookmaker") or {}),
                ))
            if include_alt_lines:
                for alt in sgo.iter_alt_lines(event, odd):
                    if alt["fair_prob"] * 100 >= min_probability:
                        rows.append(row(
                            match, odd, "alt", alt["line"], alt["fair_prob"],
                            alt["best_odds"], alt["best_book"], alt["n_books"],
                        ))

    if not rows:
        return (f"No {league_id.upper()} outcomes at or above {min_probability}% fair "
                f"probability across {len(events)} upcoming events.")

    df = pd.DataFrame(rows).sort_values("Fair Prob (%)", ascending=False)
    total = len(df)
    df = df.head(max_rows)
    header = f"{total} outcomes >= {min_probability}% across {len(events)} events"
    if total > max_rows:
        header += f" (showing top {max_rows})"
    return header + "\n" + df.to_string(index=False)


def _fair_pct(event: dict, odd_id: str) -> str:
    dec = sgo.american_to_decimal((event.get("odds") or {}).get(odd_id, {}).get("fairOdds"))
    return f"{100 / dec:.1f}%" if dec else "n/a"


@mcp.tool()
def football_team_news(
    league: str = "UEFA_CHAMPIONS_LEAGUE",
    date: str | None = None,
    include_lineups: bool = True,
    max_absences_per_team: int = 8,
) -> str:
    """
    Team news from APIfootball.com for a soccer league's fixtures on a date, set
    against SGO's no-vig 3-way (regulation) win probabilities for the same match.

    Use it to check whether SGO's fair price reflects key absences. Injuries are
    APIfootball's current "injured" flag only (no reason, return date or doubtful
    status); "apps" is the player's appearances, a rough guide to whether they're
    a regular. Suspensions are not reported. Lineups appear ~20-60 min before
    kickoff and cost no extra requests.

    APIfootball cost: 1 request + 2 per fixture (one per team).

    Args:
        league: 'UEFA_CHAMPIONS_LEAGUE' or 'MLS' (soccer leagues on the SGO plan);
            'EPL' works for team news but SGO prices will be missing.
        date: Fixture date, YYYY-MM-DD in UTC. Defaults to today (UTC).
        include_lineups: Show confirmed starting XIs when announced.
        max_absences_per_team: Cap on listed absences per team.
    """
    import football_client as fb
    from datetime import datetime, timezone

    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        fixtures = fb.get_fixtures(league, date)
    except fb.FootballAPIError as e:
        return str(e)
    if not fixtures:
        return f"No {league} fixtures on {date} (UTC) in APIfootball."
    try:
        sgo_events = sgo.get_upcoming_events(league, max_events=100)
        sgo_note = ""
    except sgo.SGOError as e:
        sgo_events, sgo_note = [], f"(SGO unavailable: {e})\n"

    injured_cache: dict[str, list[dict] | str] = {}

    def absences(team_id: str) -> str:
        if team_id not in injured_cache:
            try:
                injured_cache[team_id] = fb.get_injured(team_id)
            except fb.FootballAPIError as e:
                injured_cache[team_id] = f"error: {e}"
        items = injured_cache[team_id]
        if isinstance(items, str):
            return items
        if not items:
            return "none flagged"
        shown = [f"{i['player']} ({i['position'] or '?'}, {i['apps']} apps"
                 + (f", {i['goals']} g" if i["goals"] else "") + ")"
                 for i in items[:max_absences_per_team]]
        extra = len(items) - len(shown)
        return "; ".join(shown) + (f"; +{extra} more" if extra > 0 else "")

    blocks = []
    for f in sorted(fixtures, key=lambda f: f["kickoff"]):
        ko = f["kickoff"][:16].replace("T", " ")
        lines = [f"{ko}Z  {f['home']} vs {f['away']}  [{f['status']}]"]
        event, score = fb.match_sgo_event(f, sgo_events)
        if event:
            lines.append(
                f"  SGO fair (reg): home {_fair_pct(event, 'points-home-reg-ml3way-home')}"
                f" / draw {_fair_pct(event, 'points-all-reg-ml3way-draw')}"
                f" / away {_fair_pct(event, 'points-away-reg-ml3way-away')}"
                f"   ({sgo.match_name(event)}, name match {score:.2f})"
            )
        else:
            lines.append("  SGO: no matching event (not listed, started, or names didn't match)")
        lines.append(f"  {f['home']} injured: {absences(f['home_id'])}")
        lines.append(f"  {f['away']} injured: {absences(f['away_id'])}")
        if include_lineups:
            if f["home_xi"] or f["away_xi"]:
                for side in ("home", "away"):
                    if f[f"{side}_xi"]:
                        lines.append(f"  {f[side]} XI ({f[f'{side}_formation'] or '?'}): "
                                     + ", ".join(f[f"{side}_xi"]))
            else:
                lines.append("  Lineups: not announced yet")
        blocks.append("\n".join(lines))

    header = f"{league} {date}: {len(fixtures)} fixtures (injury flags from APIfootball)\n"
    return sgo_note + header + "\n\n".join(blocks)


@mcp.tool()
def football_goals(
    league: str = "UEFA_CHAMPIONS_LEAGUE",
    date: str | None = None,
    form_matches: int = 10,
) -> str:
    """
    Goal outlook for a soccer league's fixtures on a date: will each team score
    1+ / 2+, and will the match have 2+ / 3+ goals?

    Three independent views per fixture:
      - SGO: market no-vig probability (regulation) for match over 1.5/2.5 and
        each team's over 0.5/1.5 goals. Uses fairOdds, the de-vigged consensus
        main line and de-vigged alt lines. Only for matches not yet started.
      - AF: APIfootball.com's own model probabilities (over 1.5/2.5, BTTS).
        Tends to be more extreme than the market; treat as a second opinion.
      - Form: each team's last `form_matches` finished games (all competitions)
        before the date: how often it scored 1+ / 2+, average goals for, and
        how often its matches had 2+ / 3+ goals, plus the scores (newest first).

    APIfootball cost: 2 requests + 2 per fixture.

    Args:
        league: 'UEFA_CHAMPIONS_LEAGUE' or 'MLS' (soccer on the SGO plan); 'EPL'
            works for AF predictions and form but SGO prices will be missing.
        date: Fixture date, YYYY-MM-DD in UTC. Defaults to today (UTC).
        form_matches: Recent matches per team for the form columns (default 10).
    """
    import football_client as fb
    from datetime import datetime, timezone

    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        fixtures = fb.get_fixtures(league, date)
    except fb.FootballAPIError as e:
        return str(e)
    if not fixtures:
        return f"No {league} fixtures on {date} (UTC) in APIfootball."
    notes = []
    try:
        preds = fb.get_predictions(league, date)
    except fb.FootballAPIError as e:
        preds = {}
        notes.append(f"(APIfootball predictions unavailable: {e})")
    try:
        sgo_events = sgo.get_upcoming_events(league, max_events=100, include_alt_lines=True)
    except sgo.SGOError as e:
        sgo_events = []
        notes.append(f"(SGO unavailable: {e})")

    def pct(x):
        return f"{x * 100:.0f}%" if x is not None else "–"

    def form(team_id: str) -> tuple[str, str]:
        try:
            rows = fb.get_recent_results(team_id, date, n=form_matches)
        except fb.FootballAPIError as e:
            return f"form error: {e}", ""
        n = len(rows)
        if not n:
            return "no recent results", ""
        gf = [r["gf"] for r in rows]
        tot = [r["gf"] + r["ga"] for r in rows]
        summary = (f"scored 1+ {sum(g >= 1 for g in gf)}/{n}, 2+ {sum(g >= 2 for g in gf)}/{n},"
                   f" avg {sum(gf) / n:.1f} | match 2+ {sum(t >= 2 for t in tot)}/{n},"
                   f" 3+ {sum(t >= 3 for t in tot)}/{n}")
        return summary, " ".join(f"{r['gf']}-{r['ga']}" for r in rows)

    blocks = []
    for f in sorted(fixtures, key=lambda f: f["kickoff"]):
        ko = f["kickoff"][:16].replace("T", " ")
        event, _ = fb.match_sgo_event(f, sgo_events)
        m = sgo.over_probs(event, "points-all-reg-ou-over") if event else {}
        p = preds.get(f["id"], {})
        lines = [f"{ko}Z  {f['home']} vs {f['away']}  [{f['status']}]"]
        if not event:
            lines.append("  SGO: no matching event (not listed, started, or names didn't match)")
        lines.append(
            f"  Match  o1.5: SGO {pct(m.get(1.5))} / AF {pct(p.get('over_1_5'))}"
            f"   o2.5: SGO {pct(m.get(2.5))} / AF {pct(p.get('over_2_5'))}"
            f"   BTTS: AF {pct(p.get('btts'))}"
        )
        for side in ("home", "away"):
            t = sgo.over_probs(event, f"points-{side}-reg-ou-over") if event else {}
            summary, scores = form(f[f"{side}_id"])
            lines.append(
                f"  {f[side]}: SGO 1+ {pct(t.get(0.5))}, 2+ {pct(t.get(1.5))}"
                f" | last {form_matches}: {summary}"
                + (f" | {scores}" if scores else "")
            )
        blocks.append("\n".join(lines))

    header = (f"{league} {date}: {len(fixtures)} fixtures. SGO = market no-vig %, "
              f"AF = APIfootball model %, form = all competitions, scores team-first, newest first.")
    return "\n".join(notes + [header, ""]) + "\n\n".join(blocks)


if __name__ == "__main__":
    mcp.run(transport="stdio")
