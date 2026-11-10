"""
Question answering on text-native PDFs with the full product pipeline: answer quality, abstention, faithfulness,
verifier behaviour and robustness to question noise.

Data: SQuAD v2 articles rendered as multi-page PDFs and ingested with the product's own code (see squad_corpus.py).
SQuAD v2 contains questions whose answer is NOT in the text, which gives an objective abstention test.

    python eval_textqa.py run --reasoner sovereign-qwen:latest --tag sov                      # clean questions
    python eval_textqa.py run --reasoner sovereign-qwen:latest --tag sov_typo --perturb asr_typo
    python eval_textqa.py paraphrase --model qwen2.5:3b                                        # make paraphrases once
    python eval_textqa.py run --reasoner qwen2.5vl:7b --tag base7b
    python eval_textqa.py report --tags sov base7b sov_typo
The reasoner is chosen per process (the pipeline reads REASONER_MODEL at import), so run once per model.
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

WORK = os.path.join(ROOT, "eval_work", "textqa")
OUT = os.path.join(ROOT, "runs", "textqa")


def parse():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "paraphrase", "report"):
        s = sub.add_parser(name)
        s.add_argument("--articles", type=int, default=8)
        s.add_argument("--answerable", type=int, default=200)
        s.add_argument("--unanswerable", type=int, default=100)
        s.add_argument("--seed", type=int, default=7)
        if name == "run":
            s.add_argument("--reasoner", default=None, help="model that reads the evidence (REASONER_MODEL)")
            s.add_argument("--tag", required=True)
            s.add_argument("--perturb", default="none", choices=["none", "asr_drop", "asr_typo", "paraphrase"])
            s.add_argument("--rate", type=float, default=0.15)
            s.add_argument("--fake", action="store_true", help="replace the models with a scripted stand-in (harness test only)")
        if name == "paraphrase":
            s.add_argument("--model", default="qwen2.5:3b")
        if name == "report":
            s.add_argument("--tags", nargs="+", required=True)
    return ap.parse_args()


def metrics_of(rows):
    import metrics as M
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    out = {"n_answerable": len(ans), "n_unanswerable": len(una)}
    if ans:
        out["em"] = statistics.mean(r["em"] for r in ans)
        out["f1"] = statistics.mean(r["f1"] for r in ans)
        out["f1_ci95"] = list(M.bootstrap_ci([r["f1"] for r in ans]))
        out["false_abstain_rate"] = statistics.mean(1.0 if r["abstained"] else 0.0 for r in ans)
    if una:
        out["abstention_correctness"] = statistics.mean(1.0 if r["abstained"] else 0.0 for r in una)       # declined when it should
        out["hallucination_on_unanswerable"] = 1.0 - out["abstention_correctness"]
        out["abstention_ci95"] = list(M.bootstrap_ci([1.0 if r["abstained"] else 0.0 for r in una]))
    shown = [r for r in rows if not r["abstained"]]
    out["answered_share"] = len(shown) / len(rows) if rows else 0.0
    if rows:
        out["overall_accuracy"] = statistics.mean(1.0 if r["correct"] else 0.0 for r in rows)               # SQuAD-v2 style: right answer, or right refusal
    if shown:
        out["precision_of_shown_answers"] = statistics.mean(1.0 if r["correct"] else 0.0 for r in shown)
        out["answer_not_in_document_rate"] = statistics.mean(0.0 if r["grounded"] else 1.0 for r in shown)  # unsupported-claim rate, strict
        out["writer_unsupported_figures_rate"] = statistics.mean(1.0 if r["unsupported_claims"] else 0.0 for r in shown)
    verified = [r for r in shown if r["verified"]]
    flagged = [r for r in shown if not r["verified"]]
    out["verified_share_of_shown"] = len(verified) / len(shown) if shown else None
    out["accepted_answer_precision"] = statistics.mean(1.0 if r["correct"] else 0.0 for r in verified) if verified else None
    out["flagged_but_correct_rate"] = statistics.mean(1.0 if r["correct"] else 0.0 for r in flagged) if flagged else None      # false-reject
    out["wrong_answers_flagged"] = (sum(1 for r in flagged if not r["correct"]) / max(1, sum(1 for r in shown if not r["correct"]))) if shown else None
    secs = sorted(r["seconds"] for r in rows)
    if secs:
        out["latency_p50_s"], out["latency_p95_s"] = secs[len(secs) // 2], secs[int(0.95 * (len(secs) - 1))]
    out["mean_escalations"] = statistics.mean(r["retries"] for r in rows) if rows else 0
    return out


def main():
    args = parse()
    if args.cmd == "run" and args.reasoner:
        os.environ["REASONER_MODEL"] = args.reasoner     # must be set before the pipeline module is imported
    import offline  # noqa: F401
    import metrics as M
    import robustness as R

    os.makedirs(OUT, exist_ok=True)
    if args.cmd == "report":
        return report(args)

    # ---- the document set and the question sample are identical for every run (fixed seeds)
    import squad_corpus as SC
    work = WORK
    fresh = not os.path.exists(os.path.join(work, "ocr_cache"))
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    articles, rows = SC.build_corpus(work, n_articles=args.articles, seed=args.seed, cache_dir=os.path.join(ROOT, "eval_work", "hf_datasets"))
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    rng = random.Random(args.seed)
    rng.shuffle(ans)
    rng.shuffle(una)
    questions = ans[: args.answerable] + una[: args.unanswerable]
    qfile = os.path.join(OUT, "questions.json")
    json.dump([{k: q[k] for k in ("id", "doc_id", "question", "answers", "answerable")} for q in questions], open(qfile, "w", encoding="utf-8"), indent=1)
    only = os.environ.get("QA_ONLY_IDS")      # ablations: re-run just these question ids (a JSON list)
    if only:
        keep = set(json.load(open(only, encoding="utf-8")))
        questions = [q for q in questions if q["id"] in keep]

    if args.cmd == "paraphrase":
        import agentic_graph as g
        mapping = {}
        for i, q in enumerate(questions, 1):
            raw, _, _ = g.call_ollama(args.model, R.PARAPHRASE_PROMPT.format(question=q["question"]), None, 60)
            text = raw.strip().split("\n")[0].strip().strip('"')
            mapping[q["id"]] = text if text and text.lower() != q["question"].lower() else q["question"]
            if i % 25 == 0:
                print(f"  paraphrased {i}/{len(questions)}", flush=True)
        json.dump(mapping, open(os.path.join(OUT, "paraphrases.json"), "w", encoding="utf-8"), indent=1)
        changed = sum(1 for q in questions if mapping[q["id"]] != q["question"])
        print(f"paraphrases written ({changed}/{len(questions)} differ from the original)")
        return

    import process_backend
    import agentic_graph as g
    import qdrant_vault as qv
    if fresh or not os.path.isdir(os.path.join(work, "qdrant_local_storage")):
        for doc_id, a in articles.items():
            process_backend.normalize_pdf_to_structured_content(a["pdf"], doc_id, filename=doc_id + ".pdf")
        qv._get_vault_singleton().index_structured_content("ocr_cache")

    paraphrases = json.load(open(os.path.join(OUT, "paraphrases.json"), encoding="utf-8")) if args.perturb == "paraphrase" else {}
    if args.fake:
        install_fake(g, questions)

    path = os.path.join(OUT, f"{args.tag}.jsonl")
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    doc_text = {d: g.document_text_for_summary(d, budget=10 ** 7)[0] for d in articles}
    print(f"[{args.tag}] reasoner={g.VL_LARGE} perturb={args.perturb} | {len(questions)} questions, {len(done)} already done", flush=True)
    with open(path, "a", encoding="utf-8") as out:
        for n, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            text = paraphrases.get(q["id"], q["question"]) if args.perturb == "paraphrase" else R.perturb(q["question"], args.perturb, args.rate, args.seed)
            t = time.perf_counter()
            res = g.run_query(text, document_id=q["doc_id"], use_cache=False, detail="brief", force_query_type="extractive")
            secs = time.perf_counter() - t
            short = res.get("short_answer") or ""
            abstained = not short
            em = f1 = 0.0
            if q["answerable"] and short:
                em, f1 = M.exact_match(short, q["answers"]), M.token_f1(short, q["answers"])
            correct = (f1 >= 0.5) if q["answerable"] else abstained
            rec = {"id": q["id"], "answerable": q["answerable"], "question": text, "gold": q["answers"][:3], "short_answer": short, "final_answer": res.get("final_answer"),
                   "abstained": abstained, "em": em, "f1": f1, "correct": bool(correct), "verified": bool(res.get("verified")),
                   "confidence": res.get("confidence"), "unsupported_claims": res.get("unsupported_claims") or [], "verification_reason": res.get("verification_reason"),
                   "grounded": bool(short) and g.answer_grounded(short, doc_text[q["doc_id"]]), "retries": res.get("retry_count", 0), "seconds": secs,
                   "reasoner_calls": [(a["model"], a["view"], a["seconds"]) for a in res.get("attempts", [])]}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(questions)}  last: {'ABSTAIN' if abstained else short[:40]!r}  ({secs:.1f}s)", flush=True)
    report(argparse.Namespace(tags=[args.tag]))


def install_fake(g, questions):
    """Harness test only: a scripted reasoner that knows the gold answers (70% right) and refuses unanswerable ones (80%)."""
    by_q = {q["question"]: q for q in questions}
    rng = random.Random(1)

    def fake(model, prompt, image_path, n, max_pixels=None):
        for text, q in by_q.items():
            if text.lower() in prompt.lower():
                if q["answerable"]:
                    return (q["answers"][0] if rng.random() < 0.7 else "not found"), 0.9, 0.01
                return ("not found" if rng.random() < 0.8 else "Paris"), 0.8, 0.01
        return "not found", 0.1, 0.01
    g.call_ollama = fake


def report(args):
    lines = ["# Text-document QA (SQuAD v2 articles as PDFs, full pipeline)", ""]
    table, data = [], {}
    for tag in args.tags:
        path = os.path.join(OUT, f"{tag}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        data[tag] = metrics_of(rows)
    keys = [("n_answerable", "Answerable questions", "int"), ("n_unanswerable", "Unanswerable questions", "int"), ("em", "Exact match (answerable)", "pct"), ("f1", "Token F1 (answerable)", "pct"),
            ("abstention_correctness", "Abstention correctness (unanswerable)", "pct"), ("false_abstain_rate", "False abstention (answerable)", "pct"),
            ("overall_accuracy", "Overall accuracy (right answer or right refusal)", "pct"), ("precision_of_shown_answers", "Precision of shown answers", "pct"),
            ("answer_not_in_document_rate", "Unsupported answers: not found anywhere in the document", "pct"), ("writer_unsupported_figures_rate", "Answers with figures not in the evidence", "pct"),
            ("accepted_answer_precision", "Accepted-answer precision (verifier passed)", "pct"), ("flagged_but_correct_rate", "Verifier false-reject (flagged answers that were right)", "pct"),
            ("wrong_answers_flagged", "Wrong answers the verifier flagged", "pct"), ("latency_p50_s", "Latency p50 (s)", "f"), ("latency_p95_s", "Latency p95 (s)", "f")]
    lines += ["| Metric | " + " | ".join(data) + " |", "|---|" + "---|" * len(data)]
    for k, label, kind in keys:
        cells = []
        for tag in data:
            v = data[tag].get(k)
            cells.append("-" if v is None else (f"{v}" if kind == "int" else f"{v * 100:.1f}%" if kind == "pct" else f"{v:.2f}"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    json.dump(data, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
