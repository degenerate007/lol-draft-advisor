import json

with open('data/raw/progress.json', 'r', encoding='utf-8') as f:
    p = json.load(f)

print(f"Current queue size: {len(p['seed_puuids'])}")
print(f"Matches so far: {len(p['collected_rows'])}")
print(f"Crawled PUUIDs: {len(p['crawled_puuids'])}")

# Reset crawled so it re-processes the queue
p['crawled_puuids'] = []

with open('data/raw/progress.json', 'w', encoding='utf-8') as f:
    json.dump(p, f, ensure_ascii=False)

print("Done — crawled_puuids reset")