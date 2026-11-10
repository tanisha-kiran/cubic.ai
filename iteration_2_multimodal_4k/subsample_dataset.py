"""
Subsample the multimodal training set for a FAST Kaggle proxy run,
preserving the proportional mix of DocVQA / ChartQA / InfographicVQA
so the smaller run still tests all three modalities, not just whichever
happened to be first in the file.

The held-out eval set (multimodal_eval_20.jsonl) is NOT touched -- same
20 examples, so results are comparable across this quick run and the
eventual full 4,000-example RunPod run.

Usage:
    python subsample_dataset.py multimodal_train.jsonl quick_train_600.jsonl 600
"""

import json
import random
import sys
from collections import defaultdict


def get_source(record_id):
    """Infer which source dataset a record came from, based on its id prefix."""
    if record_id.startswith("docvqa_"):
        return "docvqa"
    elif record_id.startswith("chartqa_"):
        return "chartqa"
    elif record_id.startswith("infoqa_"):
        return "infoqa"
    return "unknown"


def stratified_subsample(input_path, output_path, target_size, seed=7):
    with open(input_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    by_source = defaultdict(list)
    for r in records:
        by_source[get_source(r["id"])].append(r)

    print(f"[+] Loaded {len(records)} total records")
    for source, items in by_source.items():
        print(f"    {source}: {len(items)} available")

    random.seed(seed)
    sources = [s for s in by_source if s != "unknown"]
    if not sources:
        print("[-] No recognized source prefixes found -- check your id naming convention.")
        sys.exit(1)

    per_source_target = target_size // len(sources)
    subsampled = []

    for source in sources:
        pool = by_source[source]
        random.shuffle(pool)
        take = min(per_source_target, len(pool))
        subsampled.extend(pool[:take])
        print(f"[+] Took {take} from {source}")

    # If rounding left us short of target_size, top up from whichever source has leftovers
    shortfall = target_size - len(subsampled)
    if shortfall > 0:
        leftovers = []
        for source in sources:
            already_taken = min(per_source_target, len(by_source[source]))
            leftovers.extend(by_source[source][already_taken:])
        random.shuffle(leftovers)
        subsampled.extend(leftovers[:shortfall])

    random.shuffle(subsampled)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in subsampled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[✓] Wrote {len(subsampled)} records -> {output_path}")
    final_counts = defaultdict(int)
    for r in subsampled:
        final_counts[get_source(r["id"])] += 1
    print(f"[✓] Final mix: {dict(final_counts)}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python subsample_dataset.py <input.jsonl> <output.jsonl> <target_size>")
        sys.exit(1)
    stratified_subsample(sys.argv[1], sys.argv[2], int(sys.argv[3]))
