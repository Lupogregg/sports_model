"""SQLite store for predictions, value-bet picks, price snapshots and match history.

File: data/predictions.db (gitignored). One row per (source, match, market,
book, line); re-recording updates the probability but keeps a pick's first
price, so a value bet is scored at the price actually flagged.

Markets use one vocabulary across sources so they can be compared:
  home_win, draw, away_win, match_over_1.5, match_over_2.5, match_over_3.5,
  btts, home_over_0.5, home_over_1.5, away_over_0.5, away_over_1.5
Value-bet picks use the SGO oddID as market instead (graded from SGO results).
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "predictions.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY,
    created_at      TEXT NOT NULL,
    source          TEXT NOT NULL,      -- apifootball | af_poisson | sgo_market | dixon_coles | value_bet
    league          TEXT NOT NULL DEFAULT '',
    kickoff         TEXT NOT NULL DEFAULT '',
    home            TEXT NOT NULL DEFAULT '',
    away            TEXT NOT NULL DEFAULT '',
    match_key       TEXT NOT NULL,      -- 'af:<match_id>' or 'sgo:<eventID>'
    market          TEXT NOT NULL,
    book            TEXT NOT NULL DEFAULT '',
    line            REAL NOT NULL DEFAULT -999,   -- -999 = no line
    prob            REAL,               -- model / fair probability 0-1
    odds_dec        REAL,               -- price taken (picks)
    outcome         INTEGER,            -- 1 won, 0 lost, NULL ungraded/void/push
    profit          REAL,               -- picks: profit per 1 unit staked (handles half-won quarter lines)
    close_fair_prob REAL,               -- SGO closing no-vig probability (same line)
    close_book_dec  REAL,               -- SGO closing consensus price (same line)
    graded_at       TEXT,
    note            TEXT NOT NULL DEFAULT '',
    UNIQUE (source, match_key, market, book, line)
);
CREATE INDEX IF NOT EXISTS ix_pred_ungraded ON predictions (outcome, kickoff);

CREATE TABLE IF NOT EXISTS snapshots (
    taken_at   TEXT NOT NULL,
    event_id   TEXT NOT NULL,
    odd_id     TEXT NOT NULL,
    fair_prob  REAL,
    PRIMARY KEY (taken_at, event_id, odd_id)
);

CREATE TABLE IF NOT EXISTS matches (       -- finished results cache for model fitting
    match_id   TEXT PRIMARY KEY,
    league_id  TEXT NOT NULL,
    date       TEXT NOT NULL,
    home       TEXT NOT NULL,
    away       TEXT NOT NULL,
    hg         INTEGER NOT NULL,
    ag         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_matches_league ON matches (league_id, date);

CREATE TABLE IF NOT EXISTS acca_legs (      -- every outcome the accumulator scan considered
    id          INTEGER PRIMARY KEY,
    sport       TEXT NOT NULL,
    game_id     INTEGER NOT NULL,           -- API-Sports fixture / game id
    sel         TEXT NOT NULL,              -- JSON selection key, used to settle
    kickoff     TEXT NOT NULL,              -- UTC ISO
    league      TEXT NOT NULL DEFAULT '',
    country     TEXT NOT NULL DEFAULT '',
    major       INTEGER NOT NULL DEFAULT 0,
    home        TEXT NOT NULL DEFAULT '',
    away        TEXT NOT NULL DEFAULT '',
    label       TEXT NOT NULL DEFAULT '',
    market      TEXT NOT NULL DEFAULT '',   -- bookmaker market name
    family      TEXT NOT NULL DEFAULT '',   -- e.g. 'total under', 'win (incl. OT)'
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    scans       INTEGER NOT NULL DEFAULT 1,
    first_fair  REAL NOT NULL,              -- median no-vig prob at first scan (for movement)
    fair        REAL NOT NULL,              -- ... at the latest scan
    pinnacle    REAL,                       -- Pinnacle no-vig prob, latest scan
    n_books     INTEGER NOT NULL,
    spread      REAL NOT NULL,              -- max - min no-vig prob across books
    best        REAL NOT NULL,              -- best price, latest scan
    best_book   TEXT NOT NULL DEFAULT '',
    price       REAL NOT NULL,              -- second-best price, latest scan
    chosen      INTEGER NOT NULL DEFAULT 0, -- was the game's best leg in some scan
    on_slip     INTEGER NOT NULL DEFAULT 0, -- made a slip in some scan
    outcome     INTEGER,                    -- 1 won, 0 lost, NULL ungraded / void / push
    graded_at   TEXT,
    note        TEXT NOT NULL DEFAULT '',
    UNIQUE (sport, game_id, sel)
);
CREATE INDEX IF NOT EXISTS ix_acca_ungraded ON acca_legs (graded_at, kickoff);

CREATE TABLE IF NOT EXISTS acca_slips (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL,
    lo          REAL NOT NULL,
    hi          REAL NOT NULL,
    odds        REAL NOT NULL,              -- product of leg prices (second-best)
    prob        REAL NOT NULL,              -- product of leg fair probs
    leg_ids     TEXT NOT NULL               -- JSON list of acca_legs.id
);

CREATE TABLE IF NOT EXISTS api_cache (      -- raw API responses, to save request quota
    key        TEXT PRIMARY KEY,           -- e.g. 'aps:odds:<fixture_id>'
    fetched_at TEXT NOT NULL,
    body       TEXT NOT NULL
);
"""

NO_LINE = -999.0


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    # columns added after the table was first created; scan threads may race here
    for table, col, ddl in (("predictions", "profit", "REAL"),
                            # recommended as one of the day's top single picks (acca.top_singles)
                            ("acca_legs", "single", "INTEGER NOT NULL DEFAULT 0")):
        if col not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
            try:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
            except sqlite3.OperationalError as e:
                if "duplicate column" not in str(e):
                    raise
    return con


def upsert_prediction(con: sqlite3.Connection, *, source: str, match_key: str, market: str,
                      prob: float | None, league: str = "", kickoff: str = "", home: str = "",
                      away: str = "", book: str = "", line: float | None = None,
                      odds_dec: float | None = None, note: str = "") -> None:
    """Insert a prediction, or refresh prob on an ungraded one.

    Picks (odds_dec set) keep their first price and probability: re-running a
    scan must not move the price we claimed was available.
    """
    con.execute(
        """INSERT INTO predictions (created_at, source, league, kickoff, home, away, match_key,
                                    market, book, line, prob, odds_dec, note)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT (source, match_key, market, book, line) DO UPDATE SET
               prob = CASE WHEN predictions.odds_dec IS NULL AND predictions.outcome IS NULL
                           THEN excluded.prob ELSE predictions.prob END,
               kickoff = excluded.kickoff""",
        (now(), source, league, kickoff, home, away, match_key, market, book,
         NO_LINE if line is None else float(line), prob, odds_dec, note),
    )
