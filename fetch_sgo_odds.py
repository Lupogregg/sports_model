import pandas as pd

import sgo_client as sgo


def get_upcoming_odds(league_id: str = "NBA", max_events: int = 10) -> pd.DataFrame:
    rows = []
    for event in sgo.get_upcoming_events(league_id, max_events=max_events):
        match = sgo.match_name(event)
        for odd in sgo.iter_open_odds(event):
            rows.append({
                "Event": match,
                "Market": odd.get("marketName") or odd.get("statID"),
                "Side": odd.get("sideID"),
                "Line": odd.get("bookOverUnder") or odd.get("bookSpread") or "",
                "Book Odds": odd.get("bookOdds"),
                "Odds (Decimal)": sgo.american_to_decimal(odd.get("bookOdds")),
                "Fair Odds": odd.get("fairOdds"),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(get_upcoming_odds().head(15).to_string(index=False))
