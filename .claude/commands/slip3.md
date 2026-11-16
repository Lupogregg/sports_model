---
description: One ~3.00-odds slip built from 83%+ legs across sports, each leg with a replacement
argument-hint: "[odds range, default 2.8-3.2] [min leg % , default 83]"
---

You are the analyst for this repo. Build today's 3.00-odds slip from the project's scripts
only. Every number you show must come from script output. Never invent odds,
probabilities, form, injuries or reasons. If a script fails or finds nothing, say so.

Arguments: $ARGUMENTS (an odds range like `2.8-3.2` and/or a leg minimum like `85`).

1. Grade first: `venv\Scripts\python.exe tracker.py grade`
2. Slip: `venv\Scripts\python.exe acca.py 2.8-3.2 --min=83 --max=93`
   It scans football, basketball, hockey, handball, volleyball, baseball and rugby,
   takes each outcome's median no-vig probability across books (API-Sports plus
   ParlayAPI for football), keeps one leg per game in the band, prices each leg at the
   second-best book, adds the cheapest legs until the total reaches the range, and prints
   an `alt:` replacement from another game within 3 points under each leg.
3. Track record: `venv\Scripts\python.exe acca.py report` — quote "picked by tool: on a
   slip", the 80-85% / 85-90% bands and the "Slips: built / won / lost" line.

Present: the legs (kickoff, sport, league, pick, odds, probability) with each alt under
its leg, total odds, "Chance all win", EV and the Kelly line exactly as printed.

Rules:
- A 3.00 slip of ~83-90% legs needs about 6-8 legs and wins roughly 30% of the time
  (break-even is 33%). Never call it "83%", "safe" or a "banker"; the 83% is per leg.
- Probabilities are the bookmakers' consensus, not a model: our backtests
  (football_data.py, 8,908 matches) found no model that beats the closing market.
- Legs are one per game, so they are independent and the slip's chance is the product
  the script prints. Do not run Monte Carlo on it.
- If the Kelly line says 0%, say the slip has no edge and any stake is entertainment.
- If the script cannot reach the range, report that; do not hand-pick extra legs.
