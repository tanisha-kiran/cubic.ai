"""
T7: retrieval on noisy (OCR-like) text.

Uses the same SQuAD v2 articles, PDFs, questions and product chunking as eval_retrieval.py, but adds OCR-style character
errors to the extracted text before it is indexed. The errors are substitutions only (confusable pairs such as l/1, O/0,
a/o, m/n, plus random letters), so chunk boundaries stay identical and gold chunks can be taken from the clean text.
Searches are inside one selected document, which is how the app is used.

    python eval_retrieval_noisy.py                              # error rates 0, 2, 5, 10 percent; 600 questions
    python eval_retrieval_noisy.py --rates 0 0.05 --queries 300
Writes runs/retrieval_noisy/results.json and results.md. Works in its own folder (eval_work/retrieval_noisy);
the other retrieval results are untouched.
"""
import offline  # noqa: F401

import argparse
import json
import os
import random
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import metrics as M
import squad_corpus as SC
from eval_retrieval import BM25, chunks_of, rrf

CONFUSIONS = {"l": "1", "1": "l", "o": "0", "0": "o", "O": "0", "I": "l", "a": "o", "e": "c", "c": "e", "m": "n", "n": "m",
              "i": "l", "s": "5", "b": "h", "h": "b", "u": "v", "v": "u", "t": "f", "f": "t", "g": "q", "q": "g", "B": "8", "S": "5"}


def corrupt(text, rate, rng):
    out = []
    for ch in text:
        if ch.isalnum() and rng.random() < rate:
            if ch in CONFUSIONS and rng.random() < 0.6:
                out.append(CONFUSIONS[ch])
            else:
                out.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))
        else:
            out.append(ch)
    return "".join(out)


def noisy_copy(src_dir, dst_dir, rate, seed):
    shutil.copytree(src_dir, dst_dir)
    if rate <= 0:
        return
    rng = random.Random(seed)
    for name in sorted(os.listdir(dst_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(dst_dir, name)
        data = json.load(open(path, encoding="utf-8"))
        for page in data["pages"].values():
            for block in page.get("spatial_blocks", []):
                block["text_lines"] = [corrupt(line, rate, rng) for line in block.get("text_lines", [])]
        json.dump(data, open(path, "w", encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=int, default=20)
    ap.add_argument("--queries", type=int, default=600)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.10])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join("runs", "retrieval_noisy"))
    args = ap.parse_args()

    work = os.path.join(ROOT, "eval_work", "retrieval_noisy")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.chdir(work)
    t0 = time.time()
    articles, rows = SC.build_corpus(work, n_articles=args.articles, seed=args.seed, cache_dir=os.path.join(ROOT, "eval_work", "hf_datasets"))
    import process_backend
    for doc_id, a in articles.items():
        process_backend.normalize_pdf_to_structured_content(a["pdf"], doc_id, filename=doc_id + ".pdf")
    clean_ocr = os.path.join(work, "ocr_cache")
    answerable = [r for r in rows if r["answerable"]]
    random.Random(args.seed).shuffle(answerable)
    queries = answerable[: args.queries]
    print(f"[corpus] {len(articles)} PDFs, {sum(a['pages'] for a in articles.values())} pages, evaluating {len(queries)} questions ({time.time() - t0:.0f}s)", flush=True)

    import qdrant_vault as qv
    merge_fn = qv.merge_blocks
    clean_chunks = chunks_of(clean_ocr, merge_fn)
    clean_norm = {cid: SC.alnum(t) for cid, (d, t) in clean_chunks.items()}
    report = {"corpus": {"articles": len(articles), "queries": len(queries), "embedding_model": qv.EMBEDDING_MODEL}, "rates": {}}

    for rate in args.rates:
        tag = f"cer_{int(round(rate * 100)):02d}"
        ocr_dir = os.path.join(work, f"ocr_{tag}")
        noisy_copy(clean_ocr, ocr_dir, rate, args.seed)
        qv.QDRANT_PATH = os.path.join(work, f"qdrant_{tag}")
        qv._vault_instance = None
        vault = qv.SovereignVault()
        vault.index_structured_content(ocr_dir)
        chunks = chunks_of(ocr_dir, merge_fn)
        same_ids = set(chunks) == set(clean_chunks)
        bm = BM25([(cid, t) for cid, (d, t) in chunks.items()])
        by_doc = {}
        for cid, (d, t) in chunks.items():
            by_doc.setdefault(d, set()).add(cid)
        per = {"dense": [], "bm25": [], "hybrid": []}
        for q in queries:
            win = SC.alnum(q["window"])
            gold = {cid for cid, t in clean_norm.items() if clean_chunks[cid][0] == q["doc_id"] and len(win) >= 20 and win in t}
            dense = []
            for r in vault.search(q["question"], top_k=30, document_id=q["doc_id"]):
                if r["chunk_id"] not in dense:
                    dense.append(r["chunk_id"])
            sparse = bm.rank(q["question"], restrict=by_doc[q["doc_id"]])
            for method, ranked in (("dense", dense), ("bm25", sparse), ("hybrid", rrf(dense, sparse))):
                per[method].append({"gold": gold, "ranked": ranked})
        scores = {}
        for method, res in per.items():
            rep = M.retrieval_report(res, ks=(1, 3, 5, 10))
            rep.pop("_first_ranks")
            scores[method] = rep
        report["rates"][tag] = {"character_error_rate": rate, "chunk_ids_match_clean": same_ids, "chunks": len(chunks), "scores": scores}
        line = " | ".join(f"{m}: R@1={s['recall@1']:.3f} R@5={s['recall@5']:.3f} MRR={s['mrr']:.3f}" for m, s in scores.items())
        print(f"[CER {rate:>4.0%}] chunks={len(chunks)} ids_match={same_ids} | {line}", flush=True)
        vault.close()

    os.chdir(ROOT)
    os.makedirs(args.out, exist_ok=True)
    json.dump(report, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    lines = ["# Retrieval on text with OCR-style character errors", "",
             f"{report['corpus']['articles']} articles, {report['corpus']['queries']} questions, inside one selected document, product chunking, "
             f"embedding model {report['corpus']['embedding_model']}. Errors are substitutions only; gold chunks come from the clean text.", "",
             "| Character error rate | Method | R@1 | R@3 | R@5 | MRR | nDCG@5 |", "|---|---|---|---|---|---|---|"]
    for tag, r in report["rates"].items():
        for m in ("dense", "bm25", "hybrid"):
            s = r["scores"][m]
            lines.append(f"| {r['character_error_rate']:.0%} | {m} | {s['recall@1']:.3f} | {s['recall@3']:.3f} | {s['recall@5']:.3f} | {s['mrr']:.3f} | {s['ndcg@5']:.3f} |")
    open(os.path.join(args.out, "results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nwritten {args.out}/results.md (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
