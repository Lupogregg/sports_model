import pandas as pd

import sgo_client as sgo


def check_active_sports():
    """Fetch active sports available on SGO."""
    try:
        sports = sgo.get_sports()
    except sgo.SGOError as e:
        print(f"Connection failed: {e}")
        return None
    print("Successfully connected to SGO!")
    return sports


if __name__ == "__main__":
    sports_data = check_active_sports()
    if sports_data:
        print(pd.DataFrame(sports_data).head())
