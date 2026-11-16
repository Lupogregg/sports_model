"""MCP server exposing Sports Game Odds tools to Claude (Claude Code, Claude Desktop, etc.).

Runs over stdio. Registered for Claude Code in .mcp.json.
"""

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
    import pandas as pd  # lazy: keeps server start-up under the client's connect timeout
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

    import pandas as pd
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


@mcp.tool()
def value_bets(
    league: str = "MLS",
    min_ev_percent: float = 3.0,
    max_decimal_odds: float = 6.0,
    min_books: int = 3,
    books: str = "",
    include_props: bool = False,
    max_age_minutes: float = 120,
    record: bool = False,
    max_rows: int = 40,
) -> str:
    """
    Price shopping: bookmaker prices above SGO's no-vig fair value, best EV first.

    For every open goals market (3-way, moneyline, totals, spreads, BTTS; plus
    player props with include_props) and every bookmaker's main and alt lines,
    EV = fair probability (same line) x decimal price - 1. Quarter Kelly is a
    cautious stake as % of bankroll.

    An outlier price is often stale and may be pulled or limited. The fair
    value includes the flagged book itself, and `books` restricts the scan to
    bookmakers you can actually use (SGO lists US books).

    Args:
        league: SGO league, 'MLS' or 'UEFA_CHAMPIONS_LEAGUE' on the current plan.
        min_ev_percent: Minimum EV in percent (default 3).
        max_decimal_odds: Ignore longer prices (noisy fair values).
        min_books: Minimum books behind the fair value at that line.
        books: Comma-separated bookmaker IDs to include (e.g. 'fanduel,draftkings'); empty = all.
        include_props: Also scan player props.
        max_age_minutes: Skip prices not updated within this many minutes.
        record: Save the rows as picks (price kept as first seen) for grading and CLV.
        max_rows: Rows to show.
    """
    import value_bets as vb
    try:
        events = sgo.get_upcoming_events(league, max_events=100, include_alt_lines=True)
    except sgo.SGOError as e:
        return str(e)
    rows = vb.find_value(events, min_ev=min_ev_percent / 100, min_books=min_books,
                         books=[b.strip() for b in books.split(",") if b.strip()] or None,
                         max_decimal_odds=max_decimal_odds, include_props=include_props,
                         max_age_minutes=max_age_minutes)
    head = f"{league.upper()}: {len(rows)} prices >= {min_ev_percent}% EV across {len(events)} events"
    if record and rows:
        head += f"; recorded {vb.record_picks(rows, league)} picks"
    return head + "\n" + vb.format_rows(rows, max_rows)


@mcp.tool()
def lineup_watch(league: str = "MLS", date: str | None = None, window_minutes: int = 120,
                 n_regulars: int = 11) -> str:
    """
    Team-news timing: for fixtures kicking off within `window_minutes`, list the
    regular starters (top n by appearances) missing from the announced XI, and
    SGO's fair 3-way price now vs at open vs this tool's previous snapshot.

    Flags teams missing 2+ regulars whose price hasn't moved since the last
    snapshot. Run once before lineups (baseline) and again after; e.g. /loop
    every 10-15 min around kickoff. APIfootball cost: 1 + 2 per fixture with lineups.

    Args:
        league: League key ('MLS', 'UEFA_CHAMPIONS_LEAGUE', 'EPL', ...). Non-SGO
            leagues show lineups only.
        date: Fixture date YYYY-MM-DD (UTC); default today.
        window_minutes: Look-ahead window from now.
        n_regulars: How many most-used players count as regulars.
    """
    import football_client as fb
    import lineup_watch as lw
    try:
        return lw.watch(league, date, window_minutes, n_regulars)
    except fb.FootballAPIError as e:
        return str(e)


@mcp.tool()
def record_predictions(date_from: str, date_to: str | None = None, leagues: str = "",
                       all_leagues: bool = False) -> str:
    """
    Save predictions for later scoring: APIfootball's probabilities, team goals
    derived from them, Dixon-Coles, and SGO market prices (MLS/UCL), all keyed
    to the same fixtures. Run before kickoff; grade_predictions after.

    Args:
        date_from: First fixture date YYYY-MM-DD (UTC).
        date_to: Last fixture date (default date_from).
        leagues: Comma-separated league keys (default: EPL, Championship, FA Cup,
            Ligue 1, Serie A, La Liga, Scottish Prem, Bundesliga, Austria
            Bundesliga, MLS, UCL).
        all_leagues: Also save APIfootball predictions for every league (no
            Dixon-Coles for those).
    """
    import football_client as fb
    import tracker
    try:
        return tracker.record(date_from, date_to,
                              [x.strip() for x in leagues.split(",") if x.strip()] or None,
                              all_leagues=all_leagues)
    except (fb.FootballAPIError, sgo.SGOError) as e:
        return str(e)


@mcp.tool()
def grade_predictions() -> str:
    """Grade saved predictions and picks whose games have finished (results +
    SGO closing prices for CLV)."""
    import football_client as fb
    import tracker
    try:
        return tracker.grade()
    except (fb.FootballAPIError, sgo.SGOError) as e:
        return str(e)


@mcp.tool()
def prediction_report(since: str | None = None) -> str:
    """
    Accuracy of every saved source: Brier / log loss per market vs a base-rate
    benchmark, head-to-head on the same fixtures, calibration, and for
    value-bet picks P/L, ROI and closing-line value (CLV).

    Args:
        since: Only fixtures kicking off on/after this date (YYYY-MM-DD).
    """
    import tracker
    return tracker.report(since)


@mcp.tool()
def dixon_coles_predict(league: str = "MLS", date_from: str | None = None,
                        date_to: str | None = None) -> str:
    """
    Dixon-Coles model predictions for a league's fixtures: 1X2, match over
    1.5/2.5, BTTS, each team 1+/2+ goals and expected goals. Fitted on the last
    two years of the league's results (recent games weighted more). Teams with
    under 6 matches in that window (e.g. newly promoted) are skipped.

    Args:
        league: League key ('MLS', 'EPL', 'SERIE_A', ...) or APIfootball league_id.
        date_from: First fixture date YYYY-MM-DD (UTC); default today.
        date_to: Last fixture date (default date_from).
    """
    import dixon_coles as dc
    import football_client as fb
    from datetime import datetime, timezone
    date_from = date_from or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        model, rows = dc.predict_fixtures(league, date_from, date_to)
    except fb.FootballAPIError as e:
        return str(e)
    if not rows:
        return f"No {league} fixtures {date_from}..{date_to or date_from}."
    out = [f"{league} Dixon-Coles (home adv {model.home:+.2f}, rho {model.rho:+.2f}, "
           f"{len(model.teams)} teams)",
           f"{'kickoff':16} {'fixture':40} {'H':>4} {'D':>4} {'A':>4} {'o1.5':>5} {'o2.5':>5} "
           f"{'BTTS':>5} {'H1+':>4} {'H2+':>4} {'A1+':>4} {'A2+':>4} {'xG':>9}"]
    for r in sorted(rows, key=lambda r: r["kickoff"]):
        p = r.get("pred")
        name = f"{r['home']} v {r['away']}"[:40]
        if not p:
            out.append(f"{r['kickoff'][:16].replace('T', ' '):16} {name:40} insufficient history")
            continue
        out.append(f"{r['kickoff'][:16].replace('T', ' '):16} {name:40} {p['home_win']:4.0%} "
                   f"{p['draw']:4.0%} {p['away_win']:4.0%} {p['match_over_1.5']:5.0%} "
                   f"{p['match_over_2.5']:5.0%} {p['btts']:5.0%} {p['home_over_0.5']:4.0%} "
                   f"{p['home_over_1.5']:4.0%} {p['away_over_0.5']:4.0%} {p['away_over_1.5']:4.0%} "
                   f"{p['xg_home']:.1f}-{p['xg_away']:.1f}")
    return "\n".join(out)


@mcp.tool()
def dixon_coles_backtest(league: str = "MLS", test_from: str = "2025-03-01",
                         test_to: str = "2025-10-31", use_market: bool = False) -> str:
    """
    Walk-forward backtest: refit Dixon-Coles weekly on past results only, predict
    each week, and score it (log loss / Brier, calibration) against APIfootball's
    predictions and, for MLS/UCL, SGO's closing no-vig prices; plus a betting
    simulation at SGO closing consensus prices. Slow: a season takes minutes and
    ~2 APIfootball requests per month of history (cached after the first run).

    Args:
        league: League key or APIfootball league_id.
        test_from: Start of the test period (YYYY-MM-DD).
        test_to: End of the test period.
        use_market: Also compare against SGO closing prices (MLS/UCL). Costs one
            SGO entity per match from the 2,500/month amateur allowance.
    """
    import dixon_coles as dc
    import football_client as fb
    try:
        return dc.backtest(league, test_from, test_to, use_market=use_market)
    except (fb.FootballAPIError, sgo.SGOError) as e:
        return str(e)



@mcp.tool()
def daily_picks(
    date: str | None = None,
    leagues: str = "",
    min_prob_percent: float = 85.0,
    max_prob_percent: float = 93.0,
    max_picks: int = 8,
    min_picks: int = 5,
    max_requests: int = 40,
    model_check: bool = True,
    record: bool = True,
) -> str:
    """
    Today's high-conviction outcomes: up to `max_picks` (one per fixture) whose
    market probability is between min and max percent, from API-Sports odds
    (~10 bookmakers incl. Pinnacle, margin removed, median across books).

    Markets: 1X2, double chance, draw-no-bet, match/team over-under (.5 lines),
    BTTS. Picks where Dixon-Coles disagrees by >6pp are dropped. Ranked by EV
    at the best price found. Saved to the tracker for grading.

    API-Sports free plan: 100 requests/day, one per fixture's odds (cached 3 h),
    so `max_requests` caps the scan. Six ~89% picks all win only ~50% of the time.

    Args:
        date: Fixture date YYYY-MM-DD (UTC); default today.
        leagues: Comma-separated keys (EPL, CHAMPIONSHIP, FA_CUP, LIGUE_1, SERIE_A,
            LA_LIGA, SCOTTISH_PREMIERSHIP, BUNDESLIGA, BUNDESLIGA_2,
            AUSTRIA_BUNDESLIGA, EREDIVISIE, PRIMEIRA_LIGA, MLS,
            UEFA_CHAMPIONS_LEAGUE, SERIE_B, LA_LIGA_2); empty = default set.
        min_prob_percent / max_prob_percent: Probability band.
        max_picks / min_picks: Target number of picks (never padded).
        max_requests: Max new API-Sports odds requests for this run.
        model_check: Cross-check with Dixon-Coles (uses apifootball.com requests).
        record: Save picks to the tracker.
    """
    import api_sports_client as aps
    import daily_picks as dp
    try:
        return dp.find_picks(date, [x.strip() for x in leagues.split(",") if x.strip()] or None,
                             min_prob_percent / 100, max_prob_percent / 100, max_picks, min_picks,
                             max_requests, model_check=model_check, record=record)
    except aps.APISportsError as e:
        return str(e)


@mcp.tool()
def accumulator(
    min_odds: float = 5.0,
    max_odds: float = 7.0,
    sports: str = "",
    hours: float = 24.0,
    max_requests_per_sport: int = 25,
    min_prob_percent: float = 70.0,
    max_prob_percent: float = 93.0,
    max_legs: int = 10,
    log: bool = True,
) -> str:
    """
    Build one accumulator slip with total odds between min_odds and max_odds from
    API-Sports odds across sports (football, basketball, hockey, handball,
    volleyball, baseball, rugby), one leg per game, games in the next `hours`.

    Each leg: median no-vig probability across books between min and max percent,
    priced at the second-best bookmaker price (guards against stale outliers).
    Legs are added in order of least probability lost per unit of odds. Each leg gets
    an "alt" replacement from another game within 3pp when one exists.
    Every outcome considered (50-97%) is logged for grading; see accumulator_report.

    A 3.00-odds slip of ~83%+ legs: min_odds 2.8, max_odds 3.2, min_prob_percent 83
    (about 6 legs; it wins roughly 30% of the time, which the output states).

    Each sport has its own API-Sports free quota (100 requests/day); this uses up
    to `max_requests_per_sport` odds requests per sport (cached 3 h).

    Args:
        min_odds / max_odds: Target total odds range.
        sports: Comma-separated list; empty = all of the above.
        hours: Kickoff window from now.
        max_requests_per_sport: New odds requests per sport.
        min_prob_percent / max_prob_percent: Probability band per leg.
        max_legs: Maximum legs on the slip.
        log: Save scanned legs and the slip for grading.
    """
    import acca
    return acca.find_acca(min_odds, max_odds, [s.strip().lower() for s in sports.split(",") if s.strip()] or None,
                          hours, max_requests_per_sport, min_prob_percent / 100, max_prob_percent / 100,
                          max_legs=max_legs, log=log)


@mcp.tool()
def top_singles(
    n: int = 3,
    min_prob_percent: float = 83.0,
    max_prob_percent: float = 93.0,
    sports: str = "",
    hours: float = 24.0,
    min_ev_percent: float | None = None,
    log: bool = True,
) -> str:
    """
    The day's `n` best single outcomes across sports (football, basketball, hockey,
    handball, volleyball, baseball, rugby) whose median no-vig market probability is
    between min and max percent, one per game, ranked by EV at the second-best book
    price, each with a replacement from another game within 3pp.

    Probabilities are the bookmakers' consensus, not a model (backtests found no model
    here that beats the closing market). Outcomes with EV above +10% are skipped as
    stale prices. min_ev_percent (e.g. 5) keeps only picks at or above that EV; at
    83%+ it usually leaves none, and then the tool says "No viable picks".
    Picks are logged and graded with the accumulator legs (accumulator_report).
    """
    import acca
    return acca.top_singles(n, min_prob_percent / 100, max_prob_percent / 100,
                            [s.strip().lower() for s in sports.split(",") if s.strip()] or None, hours,
                            min_ev=None if min_ev_percent is None else min_ev_percent / 100, log=log)


@mcp.tool()
def api_usage() -> str:
    """
    Remaining quota on every data source, without spending any: SGO entities this
    month (2,500 on the amateur tier), API-Sports requests today per sport (100/day
    each on the free plan; the /status call is free), and ParlayAPI credits this month
    (1,000 free) with today's allowance, and Betting Data API requests today (25/day free,
    NBA/MLB/NFL moneylines; /me is free). Check before large scans or backtests.
    """
    import api_sports_client as aps
    import parlay_client as pa
    out = []
    try:
        out.append("SGO: " + sgo.usage_summary())
    except sgo.SGOError as e:
        out.append(f"SGO: {e}")
    for sport, base in [("football", aps.BASE_URL)] + list(aps.SPORT_HOSTS.items()):
        try:
            req = (aps._get("status", base=base).get("response") or {}).get("requests") or {}
            out.append(f"API-Sports {sport}: {req.get('current', '?')} of {req.get('limit_day', '?')} used today")
        except aps.APISportsError as e:
            out.append(f"API-Sports {sport}: {e}")
    out.append(pa.usage_summary())
    import bettingdata_client as bd
    out.append(bd.usage_summary())
    return "\n".join(out)


@mcp.tool()
def parlay_odds(league: str = "EPL", max_rows: int = 30) -> str:
    """
    ParlayAPI odds for one football league: every upcoming fixture with the books that
    priced it, the median no-vig 1X2 across those books, and Polymarket's 1X2 when it
    quotes the match (shown for comparison only; it is not in the consensus).

    Costs 2 ParlayAPI credits per league unless cached (6 h); refuses when today's
    credit allowance is used up. Leagues: EPL, CHAMPIONSHIP, FA_CUP, LA_LIGA, LA_LIGA_2,
    SERIE_A, SERIE_B, BUNDESLIGA, BUNDESLIGA_2, LIGUE_1, EREDIVISIE, PRIMEIRA_LIGA,
    SCOTTISH_PREMIERSHIP, AUSTRIA_BUNDESLIGA, MLS, UEFA_CHAMPIONS_LEAGUE.
    """
    import daily_picks as dp
    import parlay_client as pa
    if not pa.enabled():
        return "PARLAY_API_KEY is not set in .env."
    if league.upper() not in pa.SPORT_KEYS:
        return f"Unknown league {league}. Use one of: {', '.join(pa.SPORT_KEYS)}"
    try:
        events = pa.get_league_odds(league)
    except pa.ParlayAPIError as e:
        return str(e)
    if events is None:
        return "No data: today's ParlayAPI credit allowance is used up and nothing is cached. " + pa.usage_summary()
    rows = []
    for e in sorted(events, key=lambda e: e.get("commence_time") or "")[:max_rows]:
        books = pa.to_aps_bookmakers(e)
        cons = dp.consensus({"bookmakers": books}, min_books=2)
        c = [cons.get((k, None), {}).get("fair") for k in ("home_win", "draw", "away_win")]
        poly = pa.polymarket_probs(e)
        line = (f"{(e.get('commence_time') or '')[:16]:16}  {e.get('home_team')} v {e.get('away_team')}: "
                f"{len(books)} books")
        if all(c):
            line += f"; books 1X2 {c[0]:.0%}/{c[1]:.0%}/{c[2]:.0%}"
        if poly:
            line += f"; Polymarket {poly['home_win']:.0%}/{poly['draw']:.0%}/{poly['away_win']:.0%}"
        rows.append(line)
    return "\n".join([f"{league.upper()}: {len(events)} upcoming events"] + rows + [pa.usage_summary()])


@mcp.tool()
def football_data_backtest(league: str = "EPL", first_season: str = "2122", last_season: str = "2526") -> str:
    """
    Walk-forward backtest of Dixon-Coles and Elo against Pinnacle's closing no-vig
    prices on football-data.co.uk results (free; no API quota). Reports log loss /
    Brier per source, the paired difference vs the market with a 95% interval,
    calibration, the daily_picks Dixon-Coles filter check and a betting simulation.

    Seasons are 4-digit codes ("2122" = 2021/22). league: EPL, LA_LIGA, BUNDESLIGA,
    SERIE_A, LIGUE_1, CHAMPIONSHIP, EREDIVISIE, PRIMEIRA_LIGA, SCOTTISH_PREMIERSHIP,
    BUNDESLIGA_2, SERIE_B, LA_LIGA_2, or TOP5 (all five big leagues). Slow: about
    2 minutes per league for five seasons (TOP5 ~11 minutes). Result on TOP5
    2021/22-2025/26: both models lose to the closing market.
    """
    import football_data as fd
    if league.upper() != "TOP5" and league.upper() not in fd.DIVS:
        return f"Unknown league {league}. Use TOP5 or one of: {', '.join(fd.DIVS)}"
    return fd.backtest(league, first_season, last_season)


@mcp.tool()
def accumulator_report(since: str | None = None, best_leg_only: bool = False) -> str:
    """
    How logged accumulator legs actually did: predicted vs actual hit rate, z-score
    and flat-stake ROI by sport, market family, probability band, number of books,
    Pinnacle vs median, book spread, movement between scans, league tier, and
    whether the tool picked the leg; plus slips won/lost. Grade first with
    grade_predictions (it also grades accumulator legs).

    Args:
        since: Only games kicking off on/after this date (YYYY-MM-DD).
        best_leg_only: Only each game's best leg (what the slip chooses from).
    """
    import acca
    return acca.report(since, all_legs=not best_leg_only)


if __name__ == "__main__":
    mcp.run(transport="stdio")
