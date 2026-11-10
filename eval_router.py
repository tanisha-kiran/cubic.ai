"""
Router ablation on requests that are NOT lookups (summary and key-point requests), where routing should matter.

The lookup benchmark forces every question to the 'extractive' type, so it cannot show what the router does.
Here every document of the text-QA corpus gets two requests ("Summarize this document." and "Give me the key points
of this document as a bulleted list."), answered by the full pipeline (router on) and with the router off
(every request treated as a lookup).

Success is fixed in advance, before any run: the answer has at least 40 words AND contains at least 3 of the
document's 8 most frequent content words. It is a crude proxy for "is a real summary", not a quality score.

    ABLATE=            python eval_router.py run --tag router_on
    ABLATE=router      python eval_router.py run --tag router_off
    python eval_router.py report --tags router_on router_off
Uses the corpus already built by eval_textqa.py (eval_work/textqa). Writes runs/router/.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
os.environ.setdefault("WRITER_MODEL", "qwen2.5:3b")      # the 3B vision model used on Kaggle is not installed on the laptop; text-only writing is all that is needed here

OUT = os.path.join(ROOT, "runs", "router")
WORK = os.path.join(ROOT, "eval_work", "textqa")
REQUESTS = ["Summarize this document.", "Give me the key points of this document as a bulleted list."]
STOP = set("""about above after again against because before being below between could does doing during each from further have having here
into more most other over same should some such than that their them then there these they this those through under until very were what when where which
while with would your also been both only many much made make makes used using use first second one two three new their called known""".split())
MIN_WORDS, MIN_TERMS = 40, 3


def key_terms(text, n=8):
    words = [w for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in STOP]
    return [w for w, _ in Counter(words).most_common(n)]


def judge(answer, terms):
    body = re.split(r"you could also ask", answer or "", flags=re.I)[0]
    words = len(body.split())
    hits = sum(1 for t in terms if t in body.lower())
    return words, hits, (words >= MIN_WORDS and hits >= MIN_TERMS)


def run(tag):
    os.makedirs(OUT, exist_ok=True)
    import offline  # noqa: F401
    import squad_corpus as SC
    os.chdir(WORK)
    articles, _ = SC.build_corpus(WORK, n_articles=8, seed=7, cache_dir=os.path.join(ROOT, "eval_work", "hf_datasets"))
    import agentic_graph as g
    path = os.path.join(OUT, f"{tag}.jsonl")
    done = {(json.loads(l)["doc_id"], json.loads(l)["request"]) for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    print(f"[{tag}] ablate={sorted(g.ABLATE)} writer={g.WRITER_MODEL} reasoner={g.VL_LARGE} | {len(articles) * len(REQUESTS)} requests, {len(done)} done", flush=True)
    with open(path, "a", encoding="utf-8") as out:
        for doc_id in articles:
            terms = key_terms(g.document_text_for_summary(doc_id, budget=10 ** 7)[0])
            for request in REQUESTS:
                if (doc_id, request) in done:
                    continue
                t = time.perf_counter()
                res = g.run_query(request, document_id=doc_id, use_cache=False, detail="detailed")
                secs = time.perf_counter() - t
                answer = res.get("final_answer") or ""
                words, hits, ok = judge(answer, terms)
                rec = {"doc_id": doc_id, "request": request, "query_type": res.get("query_type"), "words": words, "key_terms_hit": hits,
                       "success": ok, "seconds": secs, "key_terms": terms, "answer": answer[:600]}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"  {doc_id[:14]} {request[:12]!r:15} type={rec['query_type']:<10} words={words:>4} terms={hits}/8 success={ok} ({secs:.0f}s)", flush=True)


def report(tags):
    lines = ["# Router ablation on summary and key-point requests", "",
             f"Success = at least {MIN_WORDS} words and at least {MIN_TERMS} of the document's 8 most frequent content words (fixed before the runs).", "",
             "| Setting | Requests | Success | Mean words | Mean key terms hit (of 8) | Mean seconds |", "|---|---|---|---|---|---|"]
    for tag in tags:
        rows = [json.loads(l) for l in open(os.path.join(OUT, f"{tag}.jsonl"), encoding="utf-8")]
        n = len(rows)
        lines.append(f"| {tag} | {n} | {sum(r['success'] for r in rows)}/{n} ({sum(r['success'] for r in rows) / n:.0%}) | "
                     f"{sum(r['words'] for r in rows) / n:.0f} | {sum(r['key_terms_hit'] for r in rows) / n:.1f} | {sum(r['seconds'] for r in rows) / n:.0f} |")
    open(os.path.join(OUT, "results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run"); s.add_argument("--tag", required=True)
    s = sub.add_parser("report"); s.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    run(a.tag) if a.cmd == "run" else report(a.tags)
