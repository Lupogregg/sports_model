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
- Tests (offline): `venv\Scripts\python.exe -m unittest discover tests`

## Data notes (verified Nov 2026)
- APIfootball history incl. past `get_predictions` is available; fetch in ≤31-day chunks (season-long ranges time out). Its predictions scored *worse* than a base rate on 266 matches of 6 Nov 2026 (overconfident at 80%+).
- SGO finished events (`ended=true`, `startsAfter/startsBefore`) carry `closeFairOdds`, `closeBookOdds`, `closeFairOverUnder`, odd `score` and event `results[period][home|away].points`. Always pass `oddIDs` (`get_events(odd_ids=...)`): unfiltered soccer events have ~2,000 odds each and pages time out.
- SGO soccer `yn` markets ("Any Goals Yes/No") = stat > 0 for the team/match in the period. `ml3way` opposing oddID is the double chance (`away+draw`).
- **SGO budget (amateur tier): 2,500 entities/month (each event returned = 1), 10 requests/minute.** Check with `sgo_client.usage_summary()`. A value scan or lineup watch costs ~15 events per league; a season of closing prices ~540. `_get` waits 61 s and retries on 429.
- Two-way de-vig uses the power method (`sgo_client.devig_pair`); proportional de-vig overstated long-shot alt lines (e.g. over 5.5 at 20% vs 16.6%) and produced false value flags.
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
