"""
Retrieval benchmark on text-native PDFs (SQuAD v2 articles rendered as multi-page PDFs).

For every answerable question the gold evidence is the chunk that contains the text around the answer, found
automatically from SQuAD's answer offsets. Reports Recall@k, MRR, nDCG@k and answer recall for:
  * dense retrieval with the product's embedding model and chunking   <- what the app does (top-3 goes to the model)
  * a BM25 keyword baseline, and a dense+BM25 hybrid (analysis only; not in the product)
under 4 chunking variants and 2 scopes (inside one selected document / across the whole corpus).

    python eval_retrieval.py                       # defaults: 12 articles, 600 questions
    python eval_retrieval.py --articles 20 --queries 1000
Everything is written to an isolated folder (eval_work/retrieval); the app's own documents and index are untouched.
"""
import offline  # noqa: F401  (models load from the local cache)

import argparse
import json
import math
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


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 over a fixed list of (id, text) documents."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = [d[0] for d in docs]
        self.tf = [self._tf(tokens(d[1])) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        self.k1, self.b = k1, b
        df = {}
        for t in self.tf:
            for w in t:
                df[w] = df.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    @staticmethod
    def _tf(words):
        out = {}
        for w in words:
            out[w] = out.get(w, 0) + 1
        return out

    def rank(self, query, restrict=None, top=30):
        q = [w for w in tokens(query) if w in self.idf]
        scores = []
        for i, t in enumerate(self.tf):
            if restrict is not None and self.ids[i] not in restrict:
                continue
            s = 0.0
            for w in q:
                f = t.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, self.ids[i]))
        scores.sort(key=lambda x: -x[0])
        return [cid for _, cid in scores[:top]]


def rrf(*rankings, k=60, top=30):
    score = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return [cid for cid, _ in sorted(score.items(), key=lambda x: -x[1])][:top]


def chunks_of(ocr_dir, merge_fn):
    """Re-create the exact chunks the vault indexes: {chunk_id: (doc_id, text)}."""
    out = {}
    for name in sorted(os.listdir(ocr_dir)):
        if not name.endswith(".json"):
            continue
        data = json.load(open(os.path.join(ocr_dir, name), encoding="utf-8"))
        doc_id = data["doc_id"]
        for page_key, page in data["pages"].items():
            for idx, block in enumerate(merge_fn(page.get("spatial_blocks", []))):
                text = " ".join(block.get("text_lines", [])).strip()
                if text:
                    out[f"{doc_id}:{page_key}:{idx}"] = (doc_id, text)
    return out


def bootstrap(values, iterations=2000, seed=0):
    return M.bootstrap_ci(values, iterations=iterations, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--queries", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join("runs", "retrieval"))
    args = ap.parse_args()

    work = os.path.join(ROOT, "eval_work", "retrieval")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.chdir(work)                                  # the product's ingestion writes relative to the working directory

    t0 = time.time()
    articles, rows = SC.build_corpus(work, n_articles=args.articles, seed=args.seed, cache_dir=os.path.join(ROOT, "eval_work", "hf_datasets"))
    import process_backend
    for doc_id, a in articles.items():
        process_backend.normalize_pdf_to_structured_content(a["pdf"], doc_id, filename=doc_id + ".pdf")
    base_ocr = os.path.join(work, "ocr_cache")
    answerable = [r for r in rows if r["answerable"]]
    random.Random(args.seed).shuffle(answerable)
    queries = answerable[: args.queries]
    print(f"[corpus] {len(articles)} PDFs, {sum(a['pages'] for a in articles.values())} pages, "
          f"{len(rows)} questions in these articles ({len(answerable)} answerable); evaluating {len(queries)} ({time.time() - t0:.0f}s)")

    import qdrant_vault as qv
    original_merge = qv.merge_blocks
    variants = {
        "merged_600 (product)": original_merge,
        "raw_blocks": lambda blocks, target_chars=None: [{"text_lines": [l for l in b.get("text_lines", []) if l.strip()], "bbox": b.get("bbox")}
                                                         for b in blocks if any(l.strip() for l in b.get("text_lines", []))],
        "merged_1200": lambda blocks: original_merge(blocks, target_chars=1200),
    }

    report = {"corpus": {"articles": len(articles), "pages": sum(a["pages"] for a in articles.values()), "queries": len(queries),
                         "embedding_model": qv.EMBEDDING_MODEL, "source": "SQuAD v2 (validation), articles rendered as PDFs"}, "variants": {}}
    for name, merge_fn in variants.items():
        safe = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        ocr_dir = os.path.join(work, f"ocr_{safe}")
        shutil.copytree(base_ocr, ocr_dir)
        qv.QDRANT_PATH = os.path.join(work, f"qdrant_{safe}")
        qv.merge_blocks = merge_fn
        qv._vault_instance = None
        vault = qv.SovereignVault()
        vault.index_structured_content(ocr_dir)
        chunks = chunks_of(ocr_dir, merge_fn)
        norm = {cid: SC.alnum(t) for cid, (d, t) in chunks.items()}
        bm = BM25([(cid, t) for cid, (d, t) in chunks.items()])
        by_doc = {}
        for cid, (d, t) in chunks.items():
            by_doc.setdefault(d, set()).add(cid)
        lengths = [len(t) for _, t in chunks.values()]
        stats = {"chunks": len(chunks), "mean_chars": round(sum(lengths) / len(lengths)), "max_chars": max(lengths)}

        per = {("doc", "dense"): [], ("doc", "bm25"): [], ("doc", "hybrid"): [], ("all", "dense"): [], ("all", "bm25"): [], ("all", "hybrid"): []}
        ans_hits = {key: {1: 0, 3: 0, 5: 0} for key in per}
        t_search = time.time()
        for q in queries:
            win = SC.alnum(q["window"])
            gold = {cid for cid, t in norm.items() if chunks[cid][0] == q["doc_id"] and len(win) >= 20 and win in t}
            answers = [SC.alnum(a) for a in q["answers"] if a]
            for scope in ("doc", "all"):
                restrict = by_doc[q["doc_id"]] if scope == "doc" else None
                dense = []
                for r in vault.search(q["question"], top_k=30, document_id=q["doc_id"] if scope == "doc" else None):
                    if r["chunk_id"] not in dense:
                        dense.append(r["chunk_id"])
                sparse = bm.rank(q["question"], restrict=restrict)
                for method, ranked in (("dense", dense), ("bm25", sparse), ("hybrid", rrf(dense, sparse))):
                    per[(scope, method)].append({"gold": gold, "ranked": ranked})
                    for k in (1, 3, 5):
                        if any(a in norm[c] for c in ranked[:k] for a in answers):
                            ans_hits[(scope, method)][k] += 1
        elapsed = time.time() - t_search
        result = {"stats": stats, "queries_per_second": round(len(queries) * 2 / elapsed, 1), "scores": {}}
        for (scope, method), res in per.items():
            rep = M.retrieval_report(res, ks=(1, 3, 5, 10))
            ranks = rep.pop("_first_ranks")
            r3 = [1.0 if (x is not None and x <= 3) else 0.0 for x in ranks]
            mrr = [1.0 / x if x else 0.0 for x in ranks]
            rep["recall@3_ci95"] = bootstrap(r3)
            rep["mrr_ci95"] = bootstrap(mrr)
            n = max(1, len(queries))
            rep.update({f"answer_recall@{k}": ans_hits[(scope, method)][k] / n for k in (1, 3, 5)})
            result["scores"][f"{scope}/{method}"] = rep
        report["variants"][name] = result
        d = result["scores"]["doc/dense"]
        print(f"[{name:<22}] chunks={stats['chunks']:>4} mean={stats['mean_chars']:>4} chars | doc-scoped dense: "
              f"R@1={d['recall@1']:.3f} R@3={d['recall@3']:.3f} R@5={d['recall@5']:.3f} MRR={d['mrr']:.3f} | corpus-wide dense R@3={result['scores']['all/dense']['recall@3']:.3f}")
        vault.close()

    os.chdir(ROOT)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(render(report))
    print(f"\nwritten: {args.out}/results.json and results.md   (total {time.time() - t0:.0f}s)")
    print(render(report))


def render(report):
    c = report["corpus"]
    lines = [f"# Retrieval on text-native PDFs", "",
             f"Corpus: {c['articles']} Wikipedia articles from SQuAD v2 rendered as {c['pages']} PDF pages; {c['queries']} answerable questions; "
             f"embedding model {c['embedding_model']}. Gold evidence = the chunk containing the text around the answer (automatic).", ""]
    for scope, label in (("doc", "Inside one selected document (what the app does)"), ("all", "Across the whole corpus (no document selected)")):
        lines += [f"## {label}", "", "| Chunking | Method | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@5 | Answer-in-top-3 |", "|---|---|---|---|---|---|---|---|---|"]
        for name, res in report["variants"].items():
            for method in ("dense", "bm25", "hybrid"):
                s = res["scores"][f"{scope}/{method}"]
                lo, hi = s["mrr_ci95"]
                lines.append(f"| {name} | {method} | {s['recall@1']:.3f} | {s['recall@3']:.3f} | {s['recall@5']:.3f} | {s['recall@10']:.3f} | "
                             f"{s['mrr']:.3f} [{lo:.3f}, {hi:.3f}] | {s['ndcg@5']:.3f} | {s['answer_recall@3']:.3f} |")
        lines.append("")
    lines += ["Chunk statistics: " + "; ".join(f"{n}: {r['stats']['chunks']} chunks, mean {r['stats']['mean_chars']} chars" for n, r in report["variants"].items()), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
