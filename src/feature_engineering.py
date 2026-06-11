import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------

def load_data(
    matches_path: str = "data/raw/matches.csv",
    meta_path: str    = "data/champion_metadata_final.csv"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = pd.read_csv(matches_path)
    meta    = pd.read_csv(meta_path)
    print(f"Loaded {len(matches)} matches and {len(meta)} champions")
    return matches, meta

# ---------------------------------------------------------------------------
# CHAMPION LOOKUP
# ---------------------------------------------------------------------------

def build_lookup(meta: pd.DataFrame) -> dict:
    return meta.set_index("champion").to_dict(orient="index")

SCORE_COLS = [
    "engage_score", "disengage_score", "poke_score",
    "burst_score",  "sustain_score",   "cc_score",
    "mobility_score", "range_type", "dive_vulnerability", "laning_safety"
]

def get_score(lookup: dict, champion: str, col: str) -> float:
    if champion not in lookup:
        return 3.0
    return lookup[champion].get(col, 3.0)

BLUE_SLOTS = ["blue_top", "blue_jungle", "blue_mid", "blue_adc", "blue_support"]
RED_SLOTS  = ["red_top",  "red_jungle",  "red_mid",  "red_adc",  "red_support"]

def team_aggregate(row, slots, lookup, col):
    return sum(get_score(lookup, row[slot], col) for slot in slots)

def team_ranged_count(row, slots, lookup):
    return sum(get_score(lookup, row[slot], "range_type") for slot in slots)

# ---------------------------------------------------------------------------
# WIN CONDITION CLASSIFIER
# ---------------------------------------------------------------------------

def classify_win_condition(engage, poke, burst, disengage, sustain) -> str:
    scores = {
        "teamfight": engage * 1.5 + sustain,
        "poke":      poke   * 1.5 + disengage,
        "pick":      burst  * 1.5 + engage,
        "protect":   disengage * 1.5 + sustain,
    }
    return max(scores, key=scores.get)

# ---------------------------------------------------------------------------
# DAMAGE TYPE BALANCE
# ---------------------------------------------------------------------------

DAMAGE_TYPE = {
    # AP
    "Lux": 1, "Syndra": 1, "Orianna": 1, "Viktor": 1, "Veigar": 1,
    "Cassiopeia": 1, "Xerath": 1, "Zoe": 1, "Vel'Koz": 1, "Zyra": 1,
    "Lissandra": 1, "Annie": 1, "Vex": 1, "Hwei": 1, "Aurelion Sol": 1,
    "Malzahar": 1, "Ryze": 1, "Taliyah": 1, "Anivia": 1, "Brand": 1,
    "Morgana": 1, "Soraka": 1, "Janna": 1, "Nami": 1, "Karma": 1,
    "Lulu": 1, "Seraphine": 1, "Sona": 1, "Zilean": 1, "Yuumi": 1,
    "Ahri": 1, "LeBlanc": 1, "Diana": 1, "Akali": 1, "Katarina": 1,
    "Fizz": 1, "Ekko": 1, "Sylas": 1, "Neeko": 1, "Elise": 1,
    "Karthus": 1, "Vladimir": 1, "Swain": 1, "Rumble": 1, "Kennen": 1,
    "Galio": 1, "Amumu": 1, "Fiddlesticks": 1, "Maokai": 1, "Lillia": 1,
    "Teemo": 1, "Nidalee": 1, "Gragas": 1, "Singed": 1, "Heimerdinger": 1,
    "Twisted Fate": 1,
    # AD
    "Jinx": 0, "Caitlyn": 0, "Jhin": 0, "Draven": 0, "Miss Fortune": 0,
    "Ashe": 0, "Sivir": 0, "Tristana": 0, "Twitch": 0, "Xayah": 0,
    "Zeri": 0, "Samira": 0, "Nilah": 0, "Kalista": 0, "Smolder": 0,
    "Zed": 0, "Talon": 0, "Qiyana": 0, "Naafiri": 0, "Kha'Zix": 0,
    "Rengar": 0, "Nocturne": 0, "Master Yi": 0, "Fiora": 0, "Tryndamere": 0,
    "Riven": 0, "Darius": 0, "Garen": 0, "Nasus": 0, "Mordekaiser": 0,
    "Renekton": 0, "Camille": 0, "Irelia": 0, "Wukong": 0, "Xin Zhao": 0,
    "Lee Sin": 0, "Vi": 0, "Jarvan IV": 0, "Hecarim": 0, "Graves": 0,
    "Gangplank": 0, "Urgot": 0, "Sett": 0, "Gwen": 0, "Aatrox": 0,
    "Ambessa": 0, "Zaahen": 0, "Briar": 0, "Viego": 0, "Kayn": 0,
    "Aphelios": 0, "Kindred": 0, "Senna": 0,
    "Shyvana": 0, "Jax": 0, "Yasuo": 0, "Yone": 0,
    # Mixed
    "Jayce": 0.5, "Ezreal": 0.5, "Corki": 0.5, "Kai'Sa": 0.5,
    "Kog'Maw": 0.5, "Yunara": 0.5,
    # Tanks
    "Malphite": 0.5, "Cho'Gath": 0.5, "Ornn": 0.5, "Sion": 0.5,
    "Leona": 0.5, "Nautilus": 0.5, "Thresh": 0.5, "Blitzcrank": 0.5,
    "Alistar": 0.5, "Braum": 0.5, "Taric": 0.5, "Rammus": 0.5,
    "Sejuani": 0.5, "Zac": 0.5, "Poppy": 0.5, "Volibear": 0.5,
    "Warwick": 0.5, "Udyr": 0.5, "Nunu & Willump": 0.5, "Skarner": 0.5,
    "Rell": 0.5, "K'Sante": 0.5, "Illaoi": 0.5,
}

def team_damage_balance(row, slots):
    values = [DAMAGE_TYPE.get(row[slot], 0.5) for slot in slots]
    return round(sum(values) / len(values), 3)

# ---------------------------------------------------------------------------
# MAIN FEATURE ENGINEERING
# ---------------------------------------------------------------------------

def engineer_features(matches: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    lookup = build_lookup(meta)
    features = []

    print(f"Engineering features for {len(matches)} matches...")

    for idx, row in matches.iterrows():
        if idx % 500 == 0:
            print(f"  Processing match {idx}/{len(matches)}...")

        f = {}

        # ── Team aggregates ────────────────────────────────────────────────
        for col in SCORE_COLS:
            f[f"blue_{col}"] = team_aggregate(row, BLUE_SLOTS, lookup, col)
            f[f"red_{col}"]  = team_aggregate(row, RED_SLOTS,  lookup, col)

        # ── Differentials ──────────────────────────────────────────────────
        for col in ["engage_score", "disengage_score", "poke_score",
                    "burst_score", "sustain_score", "cc_score", "mobility_score"]:
            f[f"{col}_diff"] = f[f"blue_{col}"] - f[f"red_{col}"]

        # ── Rank differential ─────────────────────────────────────────────────
        # Most predictive single feature — captures skill gap between teams
        f["rank_diff"]     = row.get("rank_diff", 0)
        f["blue_avg_rank"] = row.get("blue_avg_rank", 4)
        f["red_avg_rank"]  = row.get("red_avg_rank", 4)

        # ── Ranged counts ──────────────────────────────────────────────────
        f["blue_ranged_count"] = team_ranged_count(row, BLUE_SLOTS, lookup)
        f["red_ranged_count"]  = team_ranged_count(row, RED_SLOTS,  lookup)
        f["ranged_count_diff"] = f["blue_ranged_count"] - f["red_ranged_count"]

        # ── Damage balance ─────────────────────────────────────────────────
        f["blue_damage_balance"] = team_damage_balance(row, BLUE_SLOTS)
        f["red_damage_balance"]  = team_damage_balance(row, RED_SLOTS)
        f["blue_damage_spread"]  = 1 - abs(f["blue_damage_balance"] - 0.5) * 2
        f["red_damage_spread"]   = 1 - abs(f["red_damage_balance"]  - 0.5) * 2
        f["damage_spread_diff"]  = f["blue_damage_spread"] - f["red_damage_spread"]

        # ── Win condition ──────────────────────────────────────────────────
        blue_wc = classify_win_condition(
            f["blue_engage_score"], f["blue_poke_score"],
            f["blue_burst_score"],  f["blue_disengage_score"],
            f["blue_sustain_score"]
        )
        red_wc = classify_win_condition(
            f["red_engage_score"], f["red_poke_score"],
            f["red_burst_score"],  f["red_disengage_score"],
            f["red_sustain_score"]
        )
        f["blue_win_condition"] = blue_wc
        f["red_win_condition"]  = red_wc

        # ── Key role scores ────────────────────────────────────────────────
        f["blue_adc_dive_vuln"]      = get_score(lookup, row["blue_adc"], "dive_vulnerability")
        f["red_adc_dive_vuln"]       = get_score(lookup, row["red_adc"],  "dive_vulnerability")
        f["adc_dive_vuln_diff"]      = f["blue_adc_dive_vuln"] - f["red_adc_dive_vuln"]
        f["blue_support_disengage"]  = get_score(lookup, row["blue_support"], "disengage_score")
        f["red_support_disengage"]   = get_score(lookup, row["red_support"],  "disengage_score")

        # Laning safety per role
        for slot in BLUE_SLOTS + RED_SLOTS:
            role = slot.split("_", 1)[1]
            team = slot.split("_")[0]
            f[f"{team}_{role}_laning_safety"] = get_score(lookup, row[slot], "laning_safety")

        # ── INTERACTION FEATURES ───────────────────────────────────────────
        # These capture the matchup dynamics the model was missing before.
        # Each interaction encodes a specific game mechanic relationship.

        # Blue engage into red dive vulnerability:
        # High blue engage + high red ADC dive vulnerability = massive advantage
        f["blue_engage_x_red_dive_vuln"] = (
            f["blue_engage_score"] * f["red_adc_dive_vuln"]
        )
        # Reverse — red threatening blue's carry
        f["red_engage_x_blue_dive_vuln"] = (
            f["red_engage_score"] * f["blue_adc_dive_vuln"]
        )
        # Net engage-dive advantage
        f["engage_dive_advantage"] = (
            f["blue_engage_x_red_dive_vuln"] - f["red_engage_x_blue_dive_vuln"]
        )

        # Blue poke into red laning safety:
        # Poke comps beat immobile laners (low laning safety)
        # Invert laning safety so higher = more vulnerable to poke
        red_avg_laning_safety = (
            f["red_top_laning_safety"] + f["red_jungle_laning_safety"] +
            f["red_mid_laning_safety"] + f["red_adc_laning_safety"] +
            f["red_support_laning_safety"]
        ) / 5
        blue_avg_laning_safety = (
            f["blue_top_laning_safety"] + f["blue_jungle_laning_safety"] +
            f["blue_mid_laning_safety"] + f["blue_adc_laning_safety"] +
            f["blue_support_laning_safety"]
        ) / 5

        f["blue_poke_x_red_immobility"] = (
            f["blue_poke_score"] * (6 - red_avg_laning_safety)
        )
        f["red_poke_x_blue_immobility"] = (
            f["red_poke_score"] * (6 - blue_avg_laning_safety)
        )
        f["poke_immobility_advantage"] = (
            f["blue_poke_x_red_immobility"] - f["red_poke_x_blue_immobility"]
        )

        # CC into mobility:
        # High CC is less effective against high-mobility teams
        f["blue_cc_x_red_low_mobility"] = (
            f["blue_cc_score"] * (6 - f["red_mobility_score"])
        )
        f["red_cc_x_blue_low_mobility"] = (
            f["red_cc_score"] * (6 - f["blue_mobility_score"])
        )
        f["cc_mobility_advantage"] = (
            f["blue_cc_x_red_low_mobility"] - f["red_cc_x_blue_low_mobility"]
        )

        # Disengage vs enemy engage:
        # Blue support disengage vs red total engage
        # (can blue protect their carries from red's initiation?)
        f["blue_peel_vs_red_engage"] = (
            f["blue_support_disengage"] * f["blue_disengage_score"]
        ) / (f["red_engage_score"] + 1)  # +1 avoid division by zero

        f["red_peel_vs_blue_engage"] = (
            f["red_support_disengage"] * f["red_disengage_score"]
        ) / (f["blue_engage_score"] + 1)

        # Burst vs sustain matchup:
        # High enemy sustain reduces effectiveness of burst comps
        f["blue_burst_x_red_low_sustain"] = (
            f["blue_burst_score"] * (6 - f["red_sustain_score"])
        )
        f["red_burst_x_blue_low_sustain"] = (
            f["red_burst_score"] * (6 - f["blue_sustain_score"])
        )
        f["burst_sustain_advantage"] = (
            f["blue_burst_x_red_low_sustain"] - f["red_burst_x_blue_low_sustain"]
        )

        # Damage diversity advantage:
        # More balanced damage (close to 0.5) is harder to itemize against
        f["damage_diversity_advantage"] = (
            f["blue_damage_spread"] - f["red_damage_spread"]
        )

        # Win condition clash encoding:
        # Some win conditions beat others (engage beats poke, poke beats teamfight, etc)
        wc_matchup = {
            ("teamfight", "poke"):      1,   # engage comps beat poke
            ("poke", "teamfight"):     -1,
            ("pick", "protect"):        1,   # assassin comps beat protect comps
            ("protect", "pick"):       -1,
            ("teamfight", "pick"):      1,   # teamfight beats assassination
            ("pick", "teamfight"):     -1,
            ("poke", "protect"):       -1,   # poke loses to protect
            ("protect", "poke"):        1,
        }
        f["wc_matchup_advantage"] = wc_matchup.get((blue_wc, red_wc), 0)

        # ── Encoded categoricals ───────────────────────────────────────────
        wc_map = {"teamfight": 0, "poke": 1, "pick": 2, "protect": 3}
        f["blue_wc_encoded"] = wc_map.get(blue_wc, 0)
        f["red_wc_encoded"]  = wc_map.get(red_wc, 0)

        # ── Target ────────────────────────────────────────────────────────
        f["blue_win"] = row["blue_win"]

        features.append(f)

    df = pd.DataFrame(features)
    print(f"Done. Feature matrix shape: {df.shape}")
    return df


def encode_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = pd.get_dummies(
        df,
        columns=["blue_win_condition", "red_win_condition"],
        prefix=["blue_wc", "red_wc"]
    )
    return df


if __name__ == "__main__":
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    matches, meta = load_data()
    features_df   = engineer_features(matches, meta)
    features_df   = encode_and_clean(features_df)

    out_path = "data/processed/features.csv"
    features_df.to_csv(out_path, index=False)

    print(f"\nSaved to {out_path}")
    print(f"Shape: {features_df.shape}")
    print(f"\nNew interaction features added:")
    interaction_cols = [c for c in features_df.columns if "_x_" in c or "advantage" in c]
    for c in interaction_cols:
        print(f"  {c}")