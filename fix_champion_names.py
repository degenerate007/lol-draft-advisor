"""
fix_champion_names.py
Run this ONCE from project root:
    python fix_champion_names.py

What it does:
1. Builds a name normalization map (all API variants → one canonical name)
2. Fixes champion_metadata_final.csv to use canonical names
3. Fixes progress.json to merge counts under canonical names
4. Fixes matches.csv to use canonical names in all pick columns
"""

import json
import pandas as pd
from collections import defaultdict

# ---------------------------------------------------------------------------
# STEP 1 — Define canonical names and all their known API variants
# ---------------------------------------------------------------------------
# Format: "canonical_name": ["variant1", "variant2", ...]
# Canonical name = what we'll use everywhere in our project
# Variants = what the Riot API has returned across different patches

NAME_MAP = {
    "Aurelion Sol":  ["AurelionSol"],
    "Bel'Veth":      ["Belveth"],
    "Cho'Gath":      ["Chogath"],
    "Dr. Mundo":     ["DrMundo"],
    "Fiddlesticks":  ["FiddleSticks"],
    "Jarvan IV":     ["JarvanIV"],
    "K'Sante":       ["KSante"],
    "Kai'Sa":        ["Kaisa"],
    "Kha'Zix":       ["Khazix"],
    "Kog'Maw":       ["KogMaw"],
    "LeBlanc":       ["Leblanc"],
    "Lee Sin":       ["LeeSin"],
    "Master Yi":     ["MasterYi"],
    "Miss Fortune":  ["MissFortune"],
    "Nunu & Willump":["Nunu"],
    "Rek'Sai":       ["RekSai"],
    "Renata Glasc":  ["Renata"],
    "Tahm Kench":    ["TahmKench"],
    "Twisted Fate":  ["TwistedFate"],
    "Vel'Koz":       ["Velkoz"],
    "Wukong":        ["MonkeyKing"],
    "Xin Zhao":      ["XinZhao"],
}

# Build reverse lookup: any variant → canonical
def build_reverse_map(name_map):
    reverse = {}
    for canonical, variants in name_map.items():
        # canonical maps to itself
        reverse[canonical] = canonical
        for v in variants:
            reverse[v] = canonical
    return reverse

reverse_map = build_reverse_map(NAME_MAP)

def normalize(name: str) -> str:
    """Return canonical name for any API variant, or original if not in map"""
    return reverse_map.get(name, name)

# ---------------------------------------------------------------------------
# STEP 2 — Fix champion_metadata_final.csv
# ---------------------------------------------------------------------------
print("=" * 55)
print("Fixing champion_metadata_final.csv...")

meta_path = "data/champion_metadata_final.csv"
meta_df = pd.read_csv(meta_path)

before = meta_df["champion"].tolist()
meta_df["champion"] = meta_df["champion"].apply(normalize)
after = meta_df["champion"].tolist()

changed = [(b, a) for b, a in zip(before, after) if b != a]
if changed:
    print(f"  Renamed {len(changed)} entries:")
    for b, a in changed:
        print(f"    '{b}' → '{a}'")
else:
    print("  No changes needed in metadata CSV")

# Check for duplicates after renaming
dupes = meta_df[meta_df.duplicated(subset="champion", keep=False)]
if not dupes.empty:
    print(f"\n  WARNING: Duplicates after rename:")
    print(dupes[["champion", "role"]])
    # Keep first occurrence
    meta_df = meta_df.drop_duplicates(subset="champion", keep="first")
    print("  Kept first occurrence of each duplicate")

meta_df.to_csv(meta_path, index=False)
print(f"  Saved. Total champions: {len(meta_df)}")

# ---------------------------------------------------------------------------
# STEP 3 — Fix progress.json (merge champ_match_counts)
# ---------------------------------------------------------------------------
print("\nFixing progress.json...")

progress_path = "data/raw/progress.json"
with open(progress_path, "r", encoding="utf-8") as f:
    progress = json.load(f)

old_counts = progress["champ_match_counts"]
new_counts = defaultdict(int)

for name, count in old_counts.items():
    canonical = normalize(name)
    new_counts[canonical] += count

# Show what got merged
merged = []
for canonical, variants in NAME_MAP.items():
    for v in variants:
        if v in old_counts and old_counts[v] > 0:
            merged.append(
                f"    '{v}' ({old_counts[v]}) + "
                f"'{canonical}' ({old_counts.get(canonical, 0)}) "
                f"→ '{canonical}' ({new_counts[canonical]})"
            )

if merged:
    print(f"  Merged {len(merged)} variant counts:")
    for m in merged:
        print(m)
else:
    print("  No count merges needed")

progress["champ_match_counts"] = dict(new_counts)

with open(progress_path, "w", encoding="utf-8") as f:
    json.dump(progress, f, ensure_ascii=False)
print("  Saved progress.json")

# ---------------------------------------------------------------------------
# STEP 4 — Fix matches.csv
# ---------------------------------------------------------------------------
print("\nFixing data/raw/matches.csv...")

matches_path = "data/raw/matches.csv"
matches_df = pd.read_csv(matches_path)

pick_cols = [
    "blue_top", "blue_jungle", "blue_mid", "blue_adc", "blue_support",
    "red_top",  "red_jungle",  "red_mid",  "red_adc",  "red_support"
]

total_fixes = 0
for col in pick_cols:
    before_col = matches_df[col].copy()
    matches_df[col] = matches_df[col].apply(normalize)
    fixes = (before_col != matches_df[col]).sum()
    if fixes > 0:
        print(f"  Fixed {fixes} entries in '{col}'")
        total_fixes += fixes

if total_fixes == 0:
    print("  No changes needed in matches.csv")
else:
    print(f"  Total cells fixed: {total_fixes}")

matches_df.to_csv(matches_path, index=False)
print(f"  Saved. Total matches: {len(matches_df)}")

# ---------------------------------------------------------------------------
# STEP 5 — Final coverage report
# ---------------------------------------------------------------------------
print("\n" + "=" * 55)
print("FINAL COVERAGE REPORT")
print("=" * 55)

all_champions = meta_df["champion"].tolist()
final_counts = progress["champ_match_counts"]

at_target  = [c for c in all_champions if final_counts.get(c, 0) >= 100]
below      = [(c, final_counts.get(c, 0)) for c in all_champions
               if final_counts.get(c, 0) < 100]
zero_champs = [c for c in all_champions if final_counts.get(c, 0) == 0]

print(f"Champions at 100+ matches : {len(at_target)}/{len(all_champions)}")
print(f"Champions below 100       : {len(below)}")
print(f"Champions at 0            : {len(zero_champs)}")

if below:
    print(f"\nBelow target (sorted by count):")
    for champ, count in sorted(below, key=lambda x: x[1]):
        print(f"  {champ:<20} {count}")

if zero_champs:
    print(f"\nStill at zero after fix — genuinely low pickrate or missing from CSV:")
    for c in zero_champs:
        print(f"  {c}")

print("\nDone. Now restart data_loader.py to continue collection.")
print("=" * 55)