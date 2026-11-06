# sports_model

Sports betting odds analysis using the Sports Game Odds (SGO) v2 API.

- `sgo_client.py` — shared API client (auth, pagination, odds helpers). All API access goes through here.
- `sgo_mcp_server.py` — MCP server (stdio, `mcp` 2.x `MCPServer`) registered in `.mcp.json` as `sports-game-odds`.
- `football_client.py` — APIfootball.com v3 client (fixtures, injury flags, lineups) + fuzzy matching of fixtures to SGO events; backs the `football_team_news` MCP tool. Key: `API_FOOTBALL_KEY` — an **apifootball.com** key (64 hex), NOT api-football.com/api-sports.io (different service). League IDs: UCL 3, MLS 332, EPL 152. Injuries only via `get_teams` `player_injured`; per-event `missing_players` is always empty.
- `fetch_sgo_odds.py`, `test_sgo.py` — standalone scripts.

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
