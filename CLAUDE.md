# sports_model

Sports betting odds analysis using the Sports Game Odds (SGO) v2 API.

- `sgo_client.py` — shared API client (auth, pagination, odds helpers). All API access goes through here.
- `sgo_mcp_server.py` — MCP server (stdio, `mcp` 2.x `MCPServer`) registered in `.mcp.json` as `sports-game-odds`.
- `football_client.py` — APIfootball.com v3 client (fixtures, injury flags, lineups) + fuzzy matching of fixtures to SGO events; backs the `football_team_news` MCP tool. Key: `API_FOOTBALL_KEY` — an **apifootball.com** key (64 hex), NOT api-football.com/api-sports.io (different service). League IDs: UCL 3, MLS 332, EPL 152. Injuries only via `get_teams` `player_injured`; per-event `missing_players` is always empty.
- `fetch_sgo_odds.py`, `test_sgo.py` — standalone scripts.
- `value_bets.py` — price shopping: each book's price (main + alt lines) vs SGO no-vig fair at the same line (`sgo_client.line_fair_probs`). MCP tool `value_bets`.
- `lineup_watch.py` — missing regulars in announced XIs vs SGO fair-price movement (snapshots in DB). MCP tool `lineup_watch`.
- `dixon_coles.py` — Dixon-Coles model on APIfootball results (cached in DB) + walk-forward backtest vs APIfootball predictions and SGO closing prices. CLI: `python dixon_coles.py backtest MLS 2025-03-01 2025-12-10`.
- `tracker.py` — record predictions from all sources keyed `af:<match_id>`, grade from results, report Brier/calibration/CLV. CLI: `python tracker.py record|grade|report`.
- `goal_model.py` — score-matrix → markets; Poisson fit to APIfootball probabilities (team 1+/2+).
- `db.py` — SQLite at `data/predictions.db` (gitignored).
- `api_sports_client.py` — API-Football v3 by API-Sports (`API_SPORTS_KEY`; NOT apifootball.com). Fixtures by date + odds by fixture, cached in DB `api_cache`. League IDs in `LEAGUES` (EPL 39, Ligue 1 61, Serie A 135, La Liga 140, Bundesliga 78, MLS 253, UCL 2...).
- `daily_picks.py` — 5-8 outcomes at 85-93% market probability (median power-de-vigged across ~10 books incl. Pinnacle), Dixon-Coles cross-check, one per fixture, saved as `daily_pick` and graded from API-Sports scores. MCP tool `daily_picks`; CLI `python daily_picks.py [date] [--no-record]`.
- `acca.py` — one accumulator slip at a target total odds (default 5-7) across football + API-Sports basketball/hockey/handball/volleyball/baseball/rugby (`aps.SPORT_HOSTS`, `get_games_by_date`, `get_game_odds`; same key, separate 100/day quota and per-minute pacing per sport). Legs priced at the 2nd-best book price. MCP tool `accumulator`; CLI `python acca.py 5-7 [--sports basketball,hockey] [--hours 24]`. Every scanned outcome at 50-97% is logged to DB `acca_legs` (first/latest fair for movement, Pinnacle, spread, books) and slips to `acca_slips`; `acca.grade_legs()` (also run by `tracker.grade`) settles per sport (hockey `3w`/`dc` on regulation periods, `ha` and totals on final incl. OT/shootout goal; volleyball totals > 10 are points, else sets); `python acca.py report` / MCP `accumulator_report` = predicted vs actual by feature, legs weighted 1/legs-per-game. Football also logs corners (total/team .5 lines, 1x2; ~1/3 of fixtures, 1-6 books) and shots / shots on target (Bet365 only, so single-book) via `acca.stat_quotes`; graded from `aps.get_fixture_statistics` (`fixtures/statistics`, free plan OK, 1 request/game, ≤25 per grade run, voided if no stats 1 day after KO). Kept off slips while `SLIP_STATS = False`.
- `parlay_client.py` — ParlayAPI (parlay-api.com/v1, `PARLAY_API_KEY`, header `X-API-Key`; free 1,000 credits/month). One `/sports/{key}/odds` call = all upcoming fixtures of a league, cost = number of markets (h2h,totals = 2) when `bookmakers=` lists ≤10 books. `augment()` converts its books (Unibet, Superbet, bet365, DraftKings, FanDuel, BetMGM, Caesars; verified 16 Nov 2026 on EPL: soccer `h2h` includes `Draw`, 20 events for 2 credits, bet365 gave totals only on 5 games; live `pinnacle` returned nothing and `pinnacle_delayed` must be requested alone — 400 `DELAYED_FEED_MUST_BE_ALONE`, not charged) to the API-Sports bookmaker shape and merges them into `daily_picks` / `acca` football odds (skips books API-Sports already has; also fills fixtures API-Sports has no odds for or skipped for its request cap). Cached 6 h in `api_cache` (`pa:odds:*`); daily spend capped at (credits left − 50) / days left in month. No-op without a key. CLI `python parlay_client.py odds EPL`. Keyless: `/v1/sports`, `/v1/bookmakers`, `/v1/meta/credit-costs`, `/v1/sandbox/...` (fake data).
- Polymarket (via ParlayAPI book `polymarket`, ~half of EPL fixtures) is excluded from the consensus (`parlay_client.EXCLUDE`); `daily_picks` logs its no-vig 1X2 as source `polymarket` next to `bk_consensus` (median of the books) keyed `aps:<fixture>`, graded by `tracker.grade`. `tracker.report` regresses (actual − books) on the gap; the gap may only be used once n ≥ 300 and the slope's 95% interval is above 0.
- `football_data.py` — football-data.co.uk CSVs (free; results, shots, Pinnacle/Betfair/bet365/average opening and closing 1X2, O/U 2.5, AH; cached in `data/football_data/`; 2025/26 has Pinnacle closing for only ~half the matches, the rest fall back to `AvgC*`). Walk-forward backtest of Dixon-Coles and Elo vs Pinnacle closing no-vig: `python football_data.py backtest TOP5 2122 2526`. `elo.py` — Elo (K 20, HFA 60, World-Football margin multiplier) + ordered-logit to 1X2.
- `daily_run.py morning|rescan` — unattended run (grade, daily picks, acca scan, reports appended to `reports/daily_<date>.txt`). `schedule_tasks.ps1` registers Windows tasks at 10:00 and 16:30 (user must run it; Claude's attempt was blocked as persistence).
- Tests (offline): `venv\Scripts\python.exe -m unittest discover tests`

## Data notes (verified Nov 2026)
- APIfootball history incl. past `get_predictions` is available; fetch in ≤31-day chunks (season-long ranges time out). Its predictions scored *worse* than a base rate on 266 matches of 6 Nov 2026 (overconfident at 80%+).
- SGO finished events (`ended=true`, `startsAfter/startsBefore`) carry `closeFairOdds`, `closeBookOdds`, `closeFairOverUnder`, odd `score` and event `results[period][home|away].points`. Always pass `oddIDs` (`get_events(odd_ids=...)`): unfiltered soccer events have ~2,000 odds each and pages time out.
- SGO soccer `yn` markets ("Any Goals Yes/No") = stat > 0 for the team/match in the period. `ml3way` opposing oddID is the double chance (`away+draw`).
- **SGO budget (amateur tier): 2,500 entities/month (each event returned = 1), 10 requests/minute.** Check with `sgo_client.usage_summary()`. A value scan or lineup watch costs ~15 events per league; a season of closing prices ~540. `_get` waits 61 s and retries on 429.
- Two-way de-vig uses the power method (`sgo_client.devig_pair`); proportional de-vig overstated long-shot alt lines (e.g. over 5.5 at 20% vs 16.6%) and produced false value flags.
- **API-Sports free plan: 100 requests/day, 10/minute** (client paces itself). Current season works for `fixtures?date=` and `odds?fixture=`, but any `league`+`season=2026` query returns "Free plans do not have access to this season, try from 2022 to 2024". Pre-match odds refresh ~every 4 h. `fixtures?date=` only allows yesterday..tomorrow ("Free plans do not have access to this date"); older games via `fixtures?id=` (`aps.get_fixture`, 1 request each; `ids=` batching blocked) — `tracker.grade` falls back to it. `/injuries?fixture=` returned nothing for EPL; fixture statistics include `expected_goals`. Its 1X2 no-vig agreed with SGO within 1-3pp on MLS.
- SGO books are US sportsbooks (unibet, betmgm, fanduel, williamhill, pointsbet, bovada, caesars, espnbet, draftkings).

## Setup / run
- Python venv at `venv/` (Windows): `venv\Scripts\python.exe -m pip install -r requirements.txt`
- API key: `SGO_API_KEY` in `.env` (gitignored; see `.env.example`). Never hardcode it.

## SGO API notes
- Responses are `{"success", "data": [...], "nextCursor"}`; paginate with `cursor`.
- League IDs are uppercase (`NBA`, `NFL`, `UEFA_CHAMPIONS_LEAGUE`).
- Current SGO subscription: soccer is limited to `MLS` and `UEFA_CHAMPIONS_LEAGUE` (`EPL` returns 400 "unavailable at your current subscription tier").
- Soccer 3-way regulation oddIDs: `points-home-reg-ml3way-home`, `points-all-reg-ml3way-draw`, `points-away-reg-ml3way-away`.
- Alt lines are only returned with `includeAltLines=true` (`include_alt_lines` in `get_upcoming_events`).
- `event["odds"]` is a dict keyed by `oddID`. Odds are American-format strings (`bookOdds`, `fairOdds`); `fairOdds` is no-vig.
