import requests
import pandas as pd
import time
import json
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("RIOT_API_KEY")
HEADERS = {"X-Riot-Token": API_KEY}
MATCH_REGION = "sea"

RANK_TO_NUM = {
    "IRON": 1, "BRONZE": 2, "SILVER": 3, "GOLD": 4,
    "PLATINUM": 5, "EMERALD": 6, "DIAMOND": 7,
    "MASTER": 8, "GRANDMASTER": 9, "CHALLENGER": 10
}

def get_match_ranks(match_id: str) -> dict | None:
    url = f"https://{MATCH_REGION}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return None

        info = r.json()["info"]
        participants = info["participants"]
        blue_team = [p for p in participants if p["teamId"] == 100]
        red_team  = [p for p in participants if p["teamId"] == 200]

        def avg_rank(team):
            ranks = [RANK_TO_NUM.get(p.get("tier", "GOLD"), 4) for p in team]
            return round(sum(ranks) / len(ranks), 2)

        blue_avg = avg_rank(blue_team)
        red_avg  = avg_rank(red_team)

        return {
            "blue_avg_rank": blue_avg,
            "red_avg_rank":  red_avg,
            "rank_diff":     round(blue_avg - red_avg, 2)
        }

    except Exception:
        return None


def enrich():
    matches_path = "data/raw/matches.csv"
    df = pd.read_csv(matches_path)

    # Skip if already enriched
    if "rank_diff" in df.columns:
        already_done = df["rank_diff"].notna().sum()
        print(f"Already enriched: {already_done}/{len(df)} rows")
        df = df[df["rank_diff"].isna()]  # only process unenriched rows
        if df.empty:
            print("All rows already enriched. Done.")
            return
    else:
        df["blue_avg_rank"] = None
        df["red_avg_rank"]  = None
        df["rank_diff"]     = None

    print(f"Enriching {len(df)} matches with rank data...")
    print(f"Estimated time: ~{round(len(df) * 1.2 / 60)} minutes")

    # Reload full df to update it
    full_df = pd.read_csv(matches_path)
    if "blue_avg_rank" not in full_df.columns:
        full_df["blue_avg_rank"] = None
        full_df["red_avg_rank"]  = None
        full_df["rank_diff"]     = None

    for i, row in df.iterrows():
        match_id = row["match_id"]
        result = get_match_ranks(match_id)

        if result:
            full_df.at[i, "blue_avg_rank"] = result["blue_avg_rank"]
            full_df.at[i, "red_avg_rank"]  = result["red_avg_rank"]
            full_df.at[i, "rank_diff"]     = result["rank_diff"]
        else:
            # Default to 0 diff if fetch fails
            full_df.at[i, "blue_avg_rank"] = 4.0
            full_df.at[i, "red_avg_rank"]  = 4.0
            full_df.at[i, "rank_diff"]     = 0.0

        time.sleep(1.2)

        # Save checkpoint every 100 rows
        if (i + 1) % 100 == 0:
            full_df.to_csv(matches_path, index=False)
            done = full_df["rank_diff"].notna().sum()
            print(f"  [{done}/{len(full_df)}] saved checkpoint")

    full_df.to_csv(matches_path, index=False)
    print(f"\nDone. All matches enriched.")
    print(f"Rank diff range: {full_df['rank_diff'].min()} to {full_df['rank_diff'].max()}")
    print(f"Mean rank diff: {full_df['rank_diff'].mean():.3f}")


if __name__ == "__main__":
    enrich()