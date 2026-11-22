"""Unattended daily run for Windows Task Scheduler (see schedule_tasks.ps1).

  python daily_run.py morning   grade everything, daily picks, accumulator scan + slip, reports
  python daily_run.py rescan    accumulator scan only (measures price movement before kickoff)

Output is appended to reports/daily_<UTC date>.txt (reports/ is gitignored). Each
step is isolated: one failing API doesn't stop the others.

API-Sports budget per day (free: 100 per sport): morning ~2 fixture dates + up to
25 odds per sport + up to 20 daily-picks odds (mostly shared with the scan's cache)
+ grading ~1-2; rescan up to 20 odds per sport.
"""

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def _step(out: list[str], title: str, fn) -> None:
    out.append(f"\n=== {title} ===")
    try:
        out.append(str(fn()))
    except Exception:
        out.append("FAILED:\n" + traceback.format_exc(limit=3))


def main(mode: str) -> str:
    import acca
    import daily_picks as dp
    import tracker

    out = [f"##### {mode} run {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC #####"]
    if mode == "morning":
        _step(out, "Grade predictions and accumulator legs", tracker.grade)
        import weekend_records as wr
        _step(out, "Grade weekend scripts (alt markets, team goals, handicap picks)", wr.grade)
        _step(out, "Weekend records report", wr.report)
        _step(out, "Daily picks (85-93%)", lambda: dp.find_picks(max_requests=20, record=True))
        _step(out, "Accumulator 5-7 (logs every leg)", lambda: acca.find_acca(5, 7, max_requests=25))
        _step(out, "Accumulator leg report", acca.report)
        _step(out, "Tracker report", tracker.report)
    elif mode == "rescan":
        _step(out, "Accumulator rescan 5-7", lambda: acca.find_acca(5, 7, max_requests=20))
    else:
        raise SystemExit(f"unknown mode {mode!r}: use morning or rescan")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    text = main(sys.argv[1] if len(sys.argv) > 1 else "morning")
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"daily_{datetime.now(timezone.utc):%Y-%m-%d}.txt"
    with path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"Saved to {path}")
