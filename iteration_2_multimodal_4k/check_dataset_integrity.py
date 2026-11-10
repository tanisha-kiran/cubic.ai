"""
Dataset Integrity Checker — run this BEFORE every training run, no exceptions.

Iterates the entire JSONL, checking that every referenced image actually
exists on disk. Catches missing/broken image references in seconds instead
of discovering them hours into a paid GPU training run.

Usage (run on Kaggle, right after mounting your dataset, BEFORE Cell 3):
    python check_dataset_integrity.py <jsonl_path> <image_root>

Example:
    python check_dataset_integrity.py \
        /kaggle/input/docvqa-sovereign/iteration_2_multimodal_4k/multimodal_train.jsonl \
        /kaggle/input/docvqa-sovereign/iteration_2_multimodal_4k/documents
"""

import json
import os
import sys
from PIL import Image


def check_integrity(jsonl_path, image_root, verbose_limit=20):
    if not os.path.exists(jsonl_path):
        print(f"[FATAL] JSONL file not found: {jsonl_path}")
        sys.exit(1)
    if not os.path.isdir(image_root):
        print(f"[FATAL] Image root directory not found: {image_root}")
        sys.exit(1)

    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    total = len(records)
    missing = []
    corrupt = []
    ok = 0

    print(f"[+] Checking {total} records against image root: {image_root}\n")

    for i, record in enumerate(records):
        image_path = record.get("image", "")
        resolved_path = image_path if os.path.isabs(image_path) else os.path.join(image_root, os.path.basename(image_path))

        if not os.path.exists(resolved_path):
            missing.append({"id": record.get("id", f"line_{i}"), "expected_path": resolved_path})
            continue

        # Also verify the file actually opens as a valid image, not just that it exists
        # (catches zero-byte files, truncated downloads, corrupt PNGs)
        try:
            with Image.open(resolved_path) as img:
                img.verify()
            ok += 1
        except Exception as e:
            corrupt.append({"id": record.get("id", f"line_{i}"), "path": resolved_path, "error": str(e)})

        if (i + 1) % 500 == 0:
            print(f"    ...checked {i + 1}/{total}")

    print(f"\n{'=' * 60}")
    print("DATASET INTEGRITY REPORT")
    print(f"{'=' * 60}")
    print(f"Total records:     {total}")
    print(f"OK:                {ok}")
    print(f"Missing files:     {len(missing)}")
    print(f"Corrupt images:    {len(corrupt)}")
    print(f"{'=' * 60}")

    if missing:
        print(f"\nFirst {min(verbose_limit, len(missing))} missing files:")
        for m in missing[:verbose_limit]:
            print(f"  [{m['id']}] expected: {m['expected_path']}")
        if len(missing) > verbose_limit:
            print(f"  ... and {len(missing) - verbose_limit} more")

    if corrupt:
        print(f"\nFirst {min(verbose_limit, len(corrupt))} corrupt images:")
        for c in corrupt[:verbose_limit]:
            print(f"  [{c['id']}] {c['path']} -- {c['error']}")

    # Write full details to a file for reference, not just terminal output
    report = {
        "jsonl_checked": jsonl_path,
        "total": total,
        "ok": ok,
        "missing": missing,
        "corrupt": corrupt,
    }
    report_path = "dataset_integrity_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[✓] Full report saved to {report_path}")

    if missing or corrupt:
        print(f"\n[✗] FAILED — {len(missing) + len(corrupt)} problem(s) found.")
        print("    DO NOT start training until this is clean. Either:")
        print("    (a) re-upload the missing images to your Kaggle dataset, or")
        print("    (b) regenerate a clean JSONL that excludes the missing/corrupt records")
        print("        (see filter_clean_jsonl() below)")
        return False
    else:
        print("\n[✓] PASSED — every referenced image exists and is a valid, openable file.")
        print("    Safe to proceed with training.")
        return True


def filter_clean_jsonl(jsonl_path, image_root, output_path):
    """
    Regenerates a JSONL containing ONLY records whose images actually exist
    and open correctly. Use this if you'd rather drop the ~handful of broken
    records than track down and re-upload them -- usually the faster fix
    when only a small percentage of files are affected.
    """
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    kept = []
    for record in records:
        image_path = record.get("image", "")
        resolved_path = image_path if os.path.isabs(image_path) else os.path.join(image_root, os.path.basename(image_path))
        if os.path.exists(resolved_path):
            try:
                with Image.open(resolved_path) as img:
                    img.verify()
                kept.append(record)
            except Exception:
                pass

    with open(output_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[✓] Kept {len(kept)}/{len(records)} valid records -> {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python check_dataset_integrity.py <jsonl_path> <image_root>")
        sys.exit(1)
    check_integrity(sys.argv[1], sys.argv[2])
