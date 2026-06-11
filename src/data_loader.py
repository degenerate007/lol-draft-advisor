import requests
import pandas as pd
import time
import os
import json
from dotenv import load_dotenv
from collections import defaultdict

load_dotenv()
API_KEY = os.getenv("RIOT_API_KEY")
HEADERS = {"X-Riot-Token": API_KEY}

PLATFORM      = "sg2"
ACCOUNT_REGION = "asia"
MATCH_REGION  = "sea"

MIN_MATCHES_PER_CHAMP = 100


def get_puuid(name: str, tag: str) -> str | None:
    url = f"https://{ACCOUNT_REGION}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{requests.utils.quote(name)}/{requests.utils.quote(tag)}"
    r = requests.get(url, headers=HEADERS, timeout=10)
    if r.status_code == 200:
        return r.json()["puuid"]
    return None


def get_match_ids(puuid: str, count: int = 100, start: int = 0) -> list:
    url = f"https://{MATCH_REGION}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids"
    params = {"queue": 420, "count": count, "start": start}
    r = requests.get(url, headers=HEADERS, params=params, timeout=10)
    if r.status_code == 200:
        return r.json()
    return []


def get_match_data(match_id: str) -> dict | None:
    url = f"https://{MATCH_REGION}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    r = requests.get(url, headers=HEADERS, timeout=10)
    if r.status_code == 200:
        return r.json()
    return None


def extract_draft_row(match_data: dict) -> dict | None:
    try:
        info = match_data["info"]
        if info["queueId"] != 420:
            return None

        participants = info["participants"]
        blue_team = [p for p in participants if p["teamId"] == 100]
        red_team  = [p for p in participants if p["teamId"] == 200]

        if len(blue_team) != 5 or len(red_team) != 5:
            return None

        return {
            "match_id":     match_data["metadata"]["matchId"],
            "patch":        info["gameVersion"],
            "blue_top":     blue_team[0]["championName"],
            "blue_jungle":  blue_team[1]["championName"],
            "blue_mid":     blue_team[2]["championName"],
            "blue_adc":     blue_team[3]["championName"],
            "blue_support": blue_team[4]["championName"],
            "red_top":      red_team[0]["championName"],
            "red_jungle":   red_team[1]["championName"],
            "red_mid":      red_team[2]["championName"],
            "red_adc":      red_team[3]["championName"],
            "red_support":  red_team[4]["championName"],
            "blue_win":     1 if blue_team[0]["win"] else 0,
        }
    except (KeyError, IndexError):
        return None


def load_progress(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "seen_match_ids": [],
        "champ_match_counts": {},
        "collected_rows": [],
        "seed_puuids": [],
        "crawled_puuids": []   # PUUIDs we've already pulled match history from
    }


def save_progress(progress: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False)


def print_coverage(champ_counts: dict, all_champions: list, target: int):
    below  = [(c, champ_counts.get(c, 0)) for c in all_champions
               if champ_counts.get(c, 0) < target]
    at     = len(all_champions) - len(below)
    print(f"\n  Coverage: {at}/{len(all_champions)} champions at {target}+ matches")
    if below:
        below_sorted = sorted(below, key=lambda x: x[1])[:10]
        print(f"  Most undercovered: {[(c, n) for c, n in below_sorted]}")


def collect(
    champion_metadata_path: str = "data/champion_metadata_final.csv",
    target_per_champ: int       = 100,
    output_path: str            = "data/raw/matches.csv",
    progress_file: str          = "data/raw/progress.json",
    save_every: int             = 50,      # save progress every N new matches
):
    os.makedirs("data/raw", exist_ok=True)

    meta_df       = pd.read_csv(champion_metadata_path)
    all_champions = meta_df["champion"].tolist()

    progress      = load_progress(progress_file)
    seen_ids      = set(progress["seen_match_ids"])
    champ_counts  = defaultdict(int, progress["champ_match_counts"])
    all_rows      = progress["collected_rows"]
    crawled_puuids = set(progress.get("crawled_puuids", []))

    # Queue of PUUIDs to process — start from seeds, expand as we go
    puuid_queue   = list(progress["seed_puuids"])

    print(f"Starting collection. Already have {len(all_rows)} matches.")
    print(f"Seed PUUIDs: {len(puuid_queue)}")
    print_coverage(champ_counts, all_champions, target_per_champ)

    def below_target():
        return any(champ_counts.get(c, 0) < target_per_champ for c in all_champions)

    queue_index = 0

    while below_target() and queue_index < len(puuid_queue):
        puuid = puuid_queue[queue_index]
        queue_index += 1

        if puuid in crawled_puuids:
            continue

        crawled_puuids.add(puuid)
        print(f"\nProcessing PUUID #{queue_index} | Total matches: {len(all_rows)}")

        # Pull up to 100 match IDs from this player
        try:
            match_ids = get_match_ids(puuid, count=100)
            time.sleep(1.2)
        except Exception as e:
            print(f"  Failed to get match IDs: {e}")
            continue

        new_matches_this_player = 0

        for match_id in match_ids:
            if match_id in seen_ids:
                continue

            seen_ids.add(match_id)

            try:
                match_data = get_match_data(match_id)
                time.sleep(1.2)
            except Exception as e:
                print(f"  Skipping {match_id}: {e}")
                continue

            if not match_data:
                continue

            row = extract_draft_row(match_data)
            if not row:
                continue

            all_rows.append(row)
            new_matches_this_player += 1

            # Update counts for ALL 10 picks in this match simultaneously
            for slot in ["blue_top", "blue_jungle", "blue_mid", "blue_adc", "blue_support",
                         "red_top",  "red_jungle",  "red_mid",  "red_adc",  "red_support"]:
                champ_counts[row[slot]] += 1

            # Add the 10 players in this match to the queue for future crawling
            # This is how we expand beyond the initial 24 seed players
            try:
                for p in match_data["metadata"]["participants"]:
                    if p not in crawled_puuids and p not in puuid_queue:
                        puuid_queue.append(p)
            except KeyError:
                pass

            # Save checkpoint every N matches
            if len(all_rows) % save_every == 0:
                progress["seen_match_ids"]   = list(seen_ids)
                progress["champ_match_counts"] = dict(champ_counts)
                progress["collected_rows"]   = all_rows
                progress["crawled_puuids"]   = list(crawled_puuids)
                progress["seed_puuids"]      = puuid_queue[:5000]  # cap queue size in file
                save_progress(progress, progress_file)
                pd.DataFrame(all_rows).to_csv(output_path, index=False)
                print(f"  [{len(all_rows)} matches] Saved checkpoint")
                print_coverage(champ_counts, all_champions, target_per_champ)

        print(f"  Got {new_matches_this_player} new matches from this player")

    # Final save
    pd.DataFrame(all_rows).to_csv(output_path, index=False)
    progress["seen_match_ids"]    = list(seen_ids)
    progress["champ_match_counts"] = dict(champ_counts)
    progress["collected_rows"]    = all_rows
    progress["crawled_puuids"]    = list(crawled_puuids)
    save_progress(progress, progress_file)

    print(f"\nDone! {len(all_rows)} total matches collected.")
    print_coverage(champ_counts, all_champions, target_per_champ)
    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    collect(
        champion_metadata_path="data/champion_metadata_final.csv",
        target_per_champ=100,
        output_path="data/raw/matches.csv",
        progress_file="data/raw/progress.json",
        save_every=50
    )