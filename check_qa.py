"""
Check the pipeline against questions with known answers, on any document you have uploaded.

    python check_qa.py --doc <document_id> --file qa_checks/diagram.jsonl
    python check_qa.py --doc <document_id> --file qa_checks/diagram.jsonl --detail brief --limit 3

Each line of the .jsonl file is one check:
    {"q": "question",
     "contains": ["text", "alt text"],   # passes if ANY appears in the answer (case-insensitive)
     "all": true,                         # ...or require ALL of them
     "not_contains": ["8000"],            # fails if any appears (catches invented answers)
     "abstain": true}                     # the source does NOT contain the answer: the reply
                                          # must say so instead of guessing
Document ids are listed by:  python check_qa.py --list

This runs the REAL models (slow on a CPU-only laptop); start Ollama first with
start_ollama_lowpower.ps1. Results are also written to runs/qa/<name>.json.
"""
import argparse
import json
import os
import re
import sys
import time

ABSTAIN_RE = re.compile(r"(does not|doesn't|do not|not (show|shown|mention|mentioned|state|stated|contain|"
                        r"provide|provided|specified|visible|appear)|no (information|mention)|cannot (find|determine))", re.I)


def judge(check, answer):
    low = answer.lower()
    wanted = [w.lower() for w in check.get("contains", [])]
    if check.get("abstain"):
        ok = bool(ABSTAIN_RE.search(answer))
        why = "said the source does not show it" if ok else "answered instead of saying it is not shown"
    elif wanted:
        hits = [w in low for w in wanted]
        ok = all(hits) if check.get("all") else any(hits)
        why = "found expected text" if ok else f"missing: {[w for w, h in zip(wanted, hits) if not h]}"
    else:
        ok, why = bool(answer.strip()), "non-empty answer"
    bad = [w for w in check.get("not_contains", []) if w.lower() in low]
    if bad:
        ok, why = False, f"contains invented text {bad}"
    return ok, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc"); ap.add_argument("--file"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--detail", default=None, choices=["brief", "detailed"]); ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    if args.list:
        for name in sorted(os.listdir("ocr_cache")):
            if name.endswith(".json"):
                d = json.load(open(os.path.join("ocr_cache", name), encoding="utf-8"))
                print(f"{d.get('doc_id', name):<60} {d.get('filename', '')}")
        return
    if not args.doc or not args.file:
        sys.exit("need --doc and --file (or --list)")

    import agentic_graph as g
    checks = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()][: args.limit]
    rows, passed = [], 0
    for i, c in enumerate(checks, 1):
        start = time.perf_counter()
        r = g.run_query(c["q"], document_id=args.doc, use_cache=False, detail=args.detail)
        ok, why = judge(c, r["final_answer"] or "")
        passed += ok
        rows.append({"q": c["q"], "ok": ok, "why": why, "seconds": round(time.perf_counter() - start, 1),
                     "answer": r["final_answer"], "type": r["query_type"]})
        print(f"{'PASS' if ok else 'FAIL'}  {i}/{len(checks)}  {rows[-1]['seconds']:>6.1f}s  [{r['query_type']}]  "
              f"{c['q'][:60]}\n        -> {why}\n        {(r['final_answer'] or '')[:160]!r}", flush=True)
    print(f"\n{passed}/{len(checks)} passed")
    os.makedirs("runs/qa", exist_ok=True)
    out = os.path.join("runs/qa", os.path.splitext(os.path.basename(args.file))[0] + ".json")
    json.dump({"doc": args.doc, "passed": passed, "total": len(checks), "rows": rows},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved", out)


if __name__ == "__main__":
    main()
