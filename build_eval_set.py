"""
Build a leakage-free held-out evaluation set.

Why this exists: the QLoRA training pool (fetch_multimodal_dataset.py) was
sampled from the DocVQA and InfographicVQA *validation* splits and the ChartQA
*train* split. So the standard validation numbers are contaminated, and
excluding only the trained question IDs is not enough -- DocVQA has several
questions per page, so an unseen question on a trained page still leaks.

This script excludes every question whose underlying DOCUMENT appears in
training (DocVQA: docId, InfographicVQA: image_url) and uses the ChartQA
*test* split, which is chart-disjoint from ChartQA train by construction.

Reads the parquet files already in the local Hugging Face cache (no network).

Usage:
    python build_eval_set.py --per-source 200            # 600 items
    python build_eval_set.py --per-source 30 --out eval_heldout/dev_90.jsonl
"""

import argparse
import glob
import json
import os
import random
from collections import Counter

import pyarrow.parquet as pq

HUB = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
SOURCES = {
    "docvqa": ("datasets--lmms-lab--DocVQA", "DocVQA/validation-*.parquet"),
    "infoqa": ("datasets--lmms-lab--DocVQA", "InfographicVQA/validation-*.parquet"),
    "chartqa": ("datasets--HuggingFaceM4--ChartQA", "data/test-*.parquet"),
}
TRAIN_FILES = ("multimodal_train.jsonl", "multimodal_eval_20.jsonl")


def parquet_files(source):
    repo, pattern = SOURCES[source]
    files = sorted(glob.glob(os.path.join(HUB, repo, "snapshots", "*", pattern)))
    if not files:
        raise SystemExit(f"No cached parquet for {source} ({repo}/{pattern}). Run load_dataset once online.")
    return files


def read_table(source, columns):
    rows = []
    for f in parquet_files(source):
        rows.extend(pq.read_table(f, columns=columns).to_pylist())
    return rows


def trained_ids():
    """IDs used for training. The 20-item eval set is excluded too so the two never overlap."""
    ids = set()
    for path in TRAIN_FILES:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                ids.update(json.loads(line)["id"] for line in f)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-source", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default=None)
    parser.add_argument("--image-dir", default="eval_heldout/images")
    args = parser.parse_args()

    out = args.out or "eval_heldout/heldout.jsonl"
    os.makedirs(args.image_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    used = trained_ids()
    rng = random.Random(args.seed)
    records, report = [], {}

    # ---------------- DocVQA / InfographicVQA: document-level exclusion
    for source, doc_key in (("docvqa", "docId"), ("infoqa", "image_url")):
        meta = read_table(source, ["questionId", doc_key])
        used_docs = {m[doc_key] for m in meta if f"{source}_{m['questionId']}" in used}
        eligible = [m["questionId"] for m in meta if m[doc_key] not in used_docs]
        # One question per document so items are independent for the CIs.
        by_doc = {}
        for m in meta:
            if m[doc_key] not in used_docs:
                by_doc.setdefault(m[doc_key], []).append(m["questionId"])
        picked_docs = rng.sample(sorted(by_doc), min(args.per_source, len(by_doc)))
        wanted = {rng.choice(by_doc[d]) for d in picked_docs}
        report[source] = {
            "questions_total": len(meta), "docs_used_in_training": len(used_docs),
            "eligible_questions": len(eligible), "eligible_docs": len(by_doc), "sampled": len(wanted),
        }

        type_key = "question_types" if source == "docvqa" else "answer_type"
        for f in parquet_files(source):
            for row in pq.read_table(f, columns=["questionId", "question", "answers", "image", type_key]).to_pylist():
                if row["questionId"] not in wanted:
                    continue
                rid = f"{source}_{row['questionId']}"
                image_path = os.path.join(args.image_dir, f"{rid}.png")
                if not os.path.exists(image_path):
                    with open(image_path, "wb") as img:
                        img.write(row["image"]["bytes"])
                records.append({
                    "id": rid, "source": source, "image": image_path.replace("\\", "/"),
                    "question": row["question"], "answers": list(row["answers"]),
                    "question_type": row[type_key] if isinstance(row[type_key], str) else
                                     ",".join(row[type_key] or []),
                })

    # ---------------- ChartQA: test split is chart-disjoint from train
    meta = read_table("chartqa", ["query", "label", "human_or_machine"])
    picked = set(rng.sample(range(len(meta)), min(args.per_source, len(meta))))
    report["chartqa"] = {"questions_total": len(meta), "split": "test", "sampled": len(picked)}
    offset = 0
    for f in parquet_files("chartqa"):
        table = pq.read_table(f).to_pylist()
        for i, row in enumerate(table):
            idx = offset + i
            if idx not in picked:
                continue
            rid = f"chartqa_test_{idx}"
            image_path = os.path.join(args.image_dir, f"{rid}.png")
            if not os.path.exists(image_path):
                with open(image_path, "wb") as img:
                    img.write(row["image"]["bytes"])
            labels = row["label"] if isinstance(row["label"], list) else [row["label"]]
            records.append({
                "id": rid, "source": "chartqa", "image": image_path.replace("\\", "/"),
                "question": row["query"], "answers": [str(l) for l in labels],
                "question_type": "human" if row["human_or_machine"] in (0, "human") else "augmented",
            })
        offset += len(table)

    rng.shuffle(records)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out.replace(".jsonl", "_provenance.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "per_source": args.per_source, "sources": report}, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"[ok] {len(records)} items -> {out}  {dict(Counter(r['source'] for r in records))}")


if __name__ == "__main__":
    main()
