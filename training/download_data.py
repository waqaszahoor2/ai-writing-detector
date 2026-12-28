"""Sample the COLING 2025 English subset (hardkazakh/gpt-vs-human-en, CC BY-SA 4.0)
through the Hugging Face datasets-server rows API, with a per-block disk cache
so a timeout never loses finished work.

Sources inside it: HC3, MAGE, M4GT (arXiv, Wikipedia, Reddit, WikiHow, ELI5, ...).
Labels: 0 = human, 1 = AI-generated (GPT-3.5 / GPT-4 / GPT-4o).
Train comes from the train split, evaluation from the validation split.
"""
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from collections import Counter

BASE = "https://datasets-server.huggingface.co/rows"
DATASET = "hardkazakh/gpt-vs-human-en"
HERE = os.path.dirname(__file__)
CACHE = os.path.join(HERE, "data", "cache")
os.makedirs(CACHE, exist_ok=True)


def fetch(split, offset, length=50):
    cache_path = os.path.join(CACHE, f"{split}-{offset}-{length}.json")
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    q = urllib.parse.urlencode(
        {"dataset": DATASET, "config": "default", "split": split,
         "offset": offset, "length": length}
    )
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                f"{BASE}?{q}", headers={"User-Agent": "ai-writing-detector-training"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{split}@{offset}: {last}")


def sample(split, total_rows, wanted, out_name):
    blocks = wanted // 50
    step = max(50, total_rows // blocks)
    offsets = [min(i * step, total_rows - 50) for i in range(blocks)]
    seen, kept, failed = set(), [], 0
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fetch, split, o): o for o in offsets}
        for fut in cf.as_completed(futures):
            try:
                data = fut.result()
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("failed block", e, flush=True)
                continue
            for item in data.get("rows", []):
                row = item["row"]
                text = (row.get("text") or "").strip()
                words = len(text.split())
                if words < 40 or words > 1200:
                    continue
                h = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                kept.append({
                    "text": text,
                    "label": int(row["label"]),
                    "source": row.get("source"),
                    "sub_source": row.get("sub_source"),
                    "model": row.get("model"),
                })
    path = os.path.join(HERE, "data", out_name)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(out_name, len(kept), "failed blocks", failed,
          Counter(r["label"] for r in kept),
          Counter(r["sub_source"] for r in kept).most_common(14), flush=True)
    return kept


if __name__ == "__main__":
    sample("train", 188398, 12000, "train.jsonl.gz")
    sample("validation", 47100, 3500, "validation.jsonl.gz")
