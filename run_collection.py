import json
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("RIOT_API_KEY")
HEADERS = {"X-Riot-Token": API_KEY}
PLATFORM = "sg2"          # summoner-v4 endpoints
ACCOUNT_REGION = "asia"   # account-v1 (PUUID lookup)
MATCH_REGION = "sea"      # match-v5 (match history + match data)

# SEA Challenger/Grandmaster seed players
# Mixed roles for maximum champion diversity
SEED_PLAYERS = [
    ("young talent", "oste"),
    ("주작매칭조작된매치소비자우롱행위", "1818"),
    ("pssss", "1619"),
    ("Stellar", "1105"),
    ("blazeee", "0911"),
    ("EradicatorOfLife", "0806"),
    ("axvd", "gwe"),
    ("BB88", "2121"),
    ("aAmazed", "noc"),
    ("jeli", "kyun"),
    ("Davion", "824"),
    ("Dato Lee", "Luv"),
    ("Rockket", "777"),
    ("死 神", "启示录"),
    ("Wind Up Bird", "4848"),
    ("sorey", "noc"),
    ("binqilin", "4642"),
    ("mina ha", "brat"),
    ("Twilight Boy", "3050"),
    ("xeneslave", "6133"),
    ("BushwaTV", "福Team"),
    ("Insurrection", "SGS"),
    ("SOYSOYSOYSOYSOY", "527"),
    ("Seranel", "bet"),
]


def get_puuid(name: str, tag: str) -> str | None:
    """Get PUUID from Riot ID"""
    # URL encode the name to handle special characters and spaces
    url = f"https://{ACCOUNT_REGION}.api.riotgames.com/riot/account/v1/accounts/by-riot-id/{requests.utils.quote(name)}/{requests.utils.quote(tag)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            return r.json()["puuid"]
        elif r.status_code == 404:
            print(f"  Not found: {name}#{tag}")
            return None
        elif r.status_code == 429:
            retry_after = int(r.headers.get("Retry-After", 10))
            print(f"  Rate limited. Waiting {retry_after}s...")
            time.sleep(retry_after + 1)
            # Retry once
            r = requests.get(url, headers=HEADERS, timeout=10)
            return r.json().get("puuid") if r.status_code == 200 else None
        else:
            print(f"  HTTP {r.status_code} for {name}#{tag}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"  Request failed for {name}#{tag}: {e}")
        return None


def main():
    
    os.makedirs("data/raw", exist_ok=True)

    print("=" * 50)
    print("Fetching PUUIDs for seed players...")
    print("=" * 50)

    puuids = []
    failed = []

    for name, tag in SEED_PLAYERS:
        print(f"Fetching: {name}#{tag}")
        puuid = get_puuid(name, tag)

        if puuid:
            puuids.append(puuid)
            print(f"  Got PUUID: {puuid[:20]}...")
        else:
            failed.append(f"{name}#{tag}")

        # Small sleep between calls to be safe
        time.sleep(1.2)

    print("\n" + "=" * 50)
    print(f"Successfully fetched: {len(puuids)}/{len(SEED_PLAYERS)} PUUIDs")

    if failed:
        print(f"Failed ({len(failed)}):")
        for f in failed:
            print(f"  - {f}")

    # Save to progress file so data_loader.py picks them up
    progress = {
        "seen_match_ids": [],
        "champ_match_counts": {},
        "collected_rows": [],
        "seed_puuids": puuids
    }

    progress_path = "data/raw/progress.json"
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(puuids)} PUUIDs to {progress_path}")
    print("\nNext step — start match collection:")
    print("  python src/data_loader.py")
    print("=" * 50)


if __name__ == "__main__":
    main()