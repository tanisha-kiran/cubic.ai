"""
T5: abstention vs. confidence threshold, computed offline from the text-QA logs (no model needed).

Rule tested: an answer is withheld ("not sure") when the model already said the answer is not in the source OR its
confidence is below a threshold t. For each t this gives the share of unanswerable questions correctly refused, the
share of answerable questions wrongly refused, and the overall accuracy (right answer shown, or right refusal).
t is chosen on a calibration fold (30% of questions, by id hash, same rule as evaluate.py) and reported on the
disjoint test fold. Reads results.zip (textqa/*.jsonl) or runs/textqa/ if it has been unpacked.

    python analyze_abstention.py
Writes runs/abstention/results.json and results.md.
"""
import hashlib
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
TAGS = {"sov": "fine-tuned (sovereign-qwen)", "base7b": "base 7B", "base3b": "base 3B"}
THRESHOLDS = [round(i * 0.05, 2) for i in range(0, 21)]


def load(tag):
    path = os.path.join(ROOT, "runs", "textqa", f"{tag}.jsonl")
    if os.path.exists(path):
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    with zipfile.ZipFile(os.path.join(ROOT, "results.zip")) as z:
        return [json.loads(l) for l in z.read(f"textqa/{tag}.jsonl").decode("utf-8").splitlines() if l.strip()]


def fold(item_id):
    return "calib" if int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 10 < 3 else "test"


def score(rows, t):
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    withheld = lambda r: bool(r["abstained"]) or r["confidence"] < t
    good_ans = sum(1 for r in ans if not withheld(r) and r["correct"])
    refused = sum(1 for r in una if withheld(r))
    false_ref = sum(1 for r in ans if withheld(r))
    shown = [r for r in rows if not withheld(r)]
    return {"threshold": t, "refusal_of_unanswerable": refused / max(1, len(una)), "false_refusal_of_answerable": false_ref / max(1, len(ans)),
            "overall_accuracy": (good_ans + refused) / max(1, len(rows)),
            "precision_of_shown": sum(1 for r in shown if r["answerable"] and r["correct"]) / max(1, len(shown)),
            "n_answerable": len(ans), "n_unanswerable": len(una)}


def main():
    out = {}
    lines = ["# Abstention against confidence threshold (text QA, offline analysis)", "",
             "Withheld = the model said the answer is not in the source, or confidence < t. t is chosen on the calibration fold "
             "(highest overall accuracy; the smallest t wins ties) and reported on the test fold.", "",
             "| Model | Setting | t | Refusal of unanswerable | False refusal of answerable | Overall accuracy | Precision of shown answers |",
             "|---|---|---|---|---|---|---|"]
    for tag, label in TAGS.items():
        rows = load(tag)
        calib = [r for r in rows if fold(r["id"]) == "calib"]
        test = [r for r in rows if fold(r["id"]) == "test"]
        best = max(THRESHOLDS, key=lambda t: (round(score(calib, t)["overall_accuracy"], 6), -t))
        current, tuned = score(test, 0.0), score(test, best)
        # the product shows low-confidence answers with a warning rather than withholding them: that is t = 0 here
        out[tag] = {"label": label, "chosen_threshold": best, "calibration_items": len(calib), "test_items": len(test),
                    "as_deployed_t0": current, "tuned": tuned, "sweep_test": [score(test, t) for t in THRESHOLDS]}
        for name, s in (("as logged (t = 0)", current), (f"tuned on calibration fold", tuned)):
            lines.append(f"| {label} | {name} | {s['threshold']:.2f} | {s['refusal_of_unanswerable']:.1%} | {s['false_refusal_of_answerable']:.1%} | "
                         f"{s['overall_accuracy']:.1%} | {s['precision_of_shown']:.1%} |")
    lines += ["", "Sweep on the test fold for the fine-tuned model:", "", "| t | Refusal of unanswerable | False refusal of answerable | Overall accuracy |", "|---|---|---|---|"]
    for s in out["sov"]["sweep_test"]:
        lines.append(f"| {s['threshold']:.2f} | {s['refusal_of_unanswerable']:.1%} | {s['false_refusal_of_answerable']:.1%} | {s['overall_accuracy']:.1%} |")
    os.makedirs(os.path.join(ROOT, "runs", "abstention"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "runs", "abstention", "results.json"), "w"), indent=2)
    open(os.path.join(ROOT, "runs", "abstention", "results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
