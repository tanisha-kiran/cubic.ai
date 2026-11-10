"""
Human-labelled hallucination catch rate.

  python faithfulness_labels.py export --tag sov --n 100      # writes runs/textqa/to_label_sov.csv
  (a person fills the last column: 1 = the shown answer is NOT supported by the source paragraph, 0 = supported)
  python faithfulness_labels.py score  --tag sov              # reads the labelled csv, prints the catch rate

The sample is stratified so the labeller sees both kinds of answer the verifier handled: roughly half of the
answers it accepted and half it flagged. A "catch" is a human-labelled hallucination that the system flagged
(verifier did not pass it, or the writer's figure check listed unsupported claims).
"""
import argparse
import csv
import json
import os
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "runs", "textqa")


def export(args):
    rows = [json.loads(l) for l in open(os.path.join(OUT, f"{args.tag}.jsonl"), encoding="utf-8")]
    questions = {q["id"]: q for q in json.load(open(os.path.join(OUT, "questions.json"), encoding="utf-8"))}
    shown = [r for r in rows if not r["abstained"]]
    flagged = [r for r in shown if (not r["verified"]) or r["unsupported_claims"]]
    passed = [r for r in shown if r not in flagged]
    rng = random.Random(3)
    pick = rng.sample(flagged, min(len(flagged), args.n // 2)) + rng.sample(passed, min(len(passed), args.n - min(len(flagged), args.n // 2)))
    rng.shuffle(pick)       # the labeller must not see which were flagged
    path = os.path.join(OUT, f"to_label_{args.tag}.csv")
    import squad_corpus as SC
    ds = SC.load_squad_v2(os.path.join(ROOT, "eval_work", "hf_datasets"))
    context = {r["id"]: r["context"] for r in ds}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "source_paragraph", "system_answer", "hallucinated_1_or_0"])
        for r in pick:
            w.writerow([r["id"], r["question"], context.get(r["id"], ""), r["short_answer"], ""])
    print(f"wrote {len(pick)} rows to {path} ({len([r for r in pick if r in flagged])} flagged by the system, hidden from the labeller). Fill the last column.")
    json.dump([r["id"] for r in flagged], open(os.path.join(OUT, f"flagged_ids_{args.tag}.json"), "w"))


def score(args):
    flagged = set(json.load(open(os.path.join(OUT, f"flagged_ids_{args.tag}.json"))))
    labels = [(r["id"], r["hallucinated_1_or_0"].strip()) for r in csv.DictReader(open(os.path.join(OUT, f"to_label_{args.tag}.csv"), encoding="utf-8"))]
    labels = [(i, int(x)) for i, x in labels if x in ("0", "1")]
    if not labels:
        raise SystemExit("no labels filled in yet")
    halluc = [i for i, x in labels if x == 1]
    clean = [i for i, x in labels if x == 0]
    out = {"labelled": len(labels), "human_hallucinated": len(halluc),
           "hallucination_caught_rate": sum(1 for i in halluc if i in flagged) / len(halluc) if halluc else None,
           "false_alarm_rate": sum(1 for i in clean if i in flagged) / len(clean) if clean else None}
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(OUT, f"hallucination_{args.tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--tag", required=True); e.add_argument("--n", type=int, default=100)
    s = sub.add_parser("score"); s.add_argument("--tag", required=True)
    a = ap.parse_args()
    {"export": export, "score": score}[a.cmd](a)
