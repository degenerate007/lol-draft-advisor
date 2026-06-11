import json

# Load one match from progress to inspect its structure
with open("data/raw/progress.json", "r", encoding="utf-8") as f:
    p = json.load(f)

# Print first collected row to see what fields we saved
print(p["collected_rows"][0])