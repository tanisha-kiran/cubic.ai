"""
Held-out evaluation on DocVQA / ChartQA / InfographicVQA: answer quality, the cascade and its verifier, calibration.

Stage 1 (run on a GPU; resumable): every model answers every item once; the answer, token-level confidence,
latency and Ollama's token counters go to runs/<tag>/<model>.jsonl. Re-running continues where it stopped.

Stage 2 (instant, no model needed): every metric is computed from those logs, including the cascade at every
confidence threshold. On image-only benchmark inputs the verifier is (refusal check + confidence >= threshold),
so a cascade result is exactly reproducible from the per-model logs:
    answer = small if small passes else large;   latency = small (+ large if escalated)
`graph-check` runs the real LangGraph pipeline on a few items to confirm the simulation matches.

The threshold is CHOSEN on a fixed calibration fold (30% of items, by id hash) and REPORTED on the disjoint test
fold, so no test label is used for tuning.

    python evaluate.py run    --models qwen2.5vl:3b qwen2.5vl:7b sovereign-qwen:latest --data eval_heldout/heldout.jsonl --tag heldout
    python evaluate.py report --models qwen2.5vl:3b qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:3b --large sovereign-qwen:latest --tag heldout
    python evaluate.py graph-check --tag heldout -n 10
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict

import agentic_graph as g
import metrics as M

SMALL, LARGE = g.VL_SMALL, g.VL_LARGE
DEFAULT_MODELS = [SMALL, LARGE]
THRESHOLDS = [round(x * 0.05, 2) for x in range(0, 21)]


def load_items(path, limit=None):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "conversations" in r:  # legacy multimodal_eval_20.jsonl schema
                r = {"id": r["id"], "source": r["id"].split("_")[0], "image": r["image"],
                     "question": r["conversations"][0]["value"].replace("<image>\n", ""),
                     "answers": r["conversations"][1]["value"], "question_type": ""}
            items.append(r)
    return items[:limit] if limit else items


def fold(item_id):
    return "calib" if int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 10 < 3 else "test"


def log_path(tag, model):
    return os.path.join("runs", tag, model.replace(":", "_").replace("/", "_") + ".jsonl")


def read_log(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


# =============================================================================
# Stage 1 -- inference
# =============================================================================
def is_degenerate(rec_or_raw):
    """Garbage generations (e.g. '????...' from an fp16 overflow / corrupted GPU state), not wrong answers."""
    raw = rec_or_raw if isinstance(rec_or_raw, str) else (rec_or_raw.get("raw") or "")
    s = raw.strip()
    return len(s) >= 8 and len(set(s)) <= 2


def unload_model(model):
    """Evict the model so the next request reloads it from scratch."""
    try:
        g.requests.post(g.OLLAMA_URL, json={"model": model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass
    time.sleep(2)


def purge_degenerate(path):
    """Drop degenerate records from a log so a resumed run regenerates them. Returns how many were dropped."""
    done = read_log(path)
    good = [r for r in done.values() if not is_degenerate(r) and not r.get("error")]   # failed records are regenerated too
    dropped = len(done) - len(good)
    if dropped:
        os.replace(path, path + ".bad")  # keep the original for the record
        with open(path, "w", encoding="utf-8") as f:
            for r in good:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dropped


def cmd_run(args):
    items = load_items(args.data, args.limit)
    os.makedirs(os.path.join("runs", args.tag), exist_ok=True)
    with open(os.path.join("runs", args.tag, "config.json"), "w") as f:
        json.dump({"data": args.data, "models": args.models, "profile": g.PROFILE, "num_predict": args.num_predict,
                   "max_pixels_override": args.max_pixels, "model_pixel_budgets": {k: v for k, v in g.MODEL_MAX_PIXELS.items()},
                   "confidence_threshold_default": g.CONFIDENCE_THRESHOLD, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    # Model-major order: each model stays loaded for its whole pass.
    for model in args.models:
        path = log_path(args.tag, model)
        dropped = purge_degenerate(path)
        if dropped:
            print(f"[{model}] dropped {dropped} degenerate records (original kept as .bad); regenerating", flush=True)
        done = read_log(path)
        todo = [it for it in items if it["id"] not in done]
        print(f"[{model}] {len(done)} done, {len(todo)} to go", flush=True)
        consecutive_connection_errors = 0
        with open(path, "a", encoding="utf-8") as out:
            for n, it in enumerate(todo, 1):
                prompt = g.build_prompt(it["question"], "", "extractive", has_image=True, model=model)
                for attempt in range(3):
                    try:
                        raw, conf, secs = g.call_ollama(model, prompt, it["image"], num_predict=args.num_predict, max_pixels=args.max_pixels)
                        error, stats = None, dict(g.LAST_STATS)
                    except Exception as e:
                        raw, conf, secs, error, stats = "", None, None, str(e), {}
                    if error or not is_degenerate(raw):
                        break
                    print(f"  degenerate output from {model} on {it['id']} (attempt {attempt + 1}); reloading model", flush=True)
                    unload_model(model)
                else:
                    error = "degenerate output (model emitting a repeated token) after 3 attempts"
                if error and ("Max retries exceeded" in error or "ConnectionError" in error or "Connection refused" in error):
                    # the model server is gone: do not log empty answers, stop so the run can be resumed after a restart
                    consecutive_connection_errors += 1
                    if consecutive_connection_errors >= 5:
                        raise RuntimeError(f"Ollama stopped answering ({error[:120]}). Restart it and run this command again; finished items are kept.")
                    continue
                consecutive_connection_errors = 0
                answer = g.clean_answer(raw)
                uncertain = (not answer) or answer.lower() == "not found" or any(p in answer.lower() for p in g.UNCERTAIN_PHRASES)
                rec = {"id": it["id"], "model": model, "source": it["source"], "answer": answer, "raw": raw,
                       "confidence": conf, "uncertain": uncertain, "seconds": secs, "error": error,
                       "load_ns": stats.get("load_duration"), "prompt_tokens": stats.get("prompt_eval_count"),
                       "prompt_ns": stats.get("prompt_eval_duration"), "gen_tokens": stats.get("eval_count"),
                       "gen_ns": stats.get("eval_duration"), "done_reason": stats.get("done_reason"),
                       **M.score_all(answer, it["answers"])}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                primary = rec[M.primary_metric(it["source"])]
                print(f"  {n}/{len(todo)} {it['id']:<22} {primary:.2f} conf={conf if conf is None else round(conf, 3)} "
                      f"{secs if secs is None else round(secs, 1)}s  pred={answer[:40]!r} gt={it['answers'][:2]}", flush=True)


# =============================================================================
# Stage 2 -- report
# =============================================================================
def passes(rec, threshold):
    """The verifier for image-only inputs: no error, no refusal, confidence >= threshold."""
    if rec["error"] or rec["uncertain"]:
        return False
    conf = rec["confidence"] if rec["confidence"] is not None else 0.8  # heuristic fallback
    return conf >= threshold


def conf_of(rec):
    """Confidence used to rank answers; refusals and errors rank last."""
    if rec["error"] or rec["uncertain"]:
        return 0.0
    return rec["confidence"] if rec["confidence"] is not None else 0.8


def primary(rec, source):
    return rec[M.primary_metric(source)]


def right(rec, source):
    return M.correct_flag(source, rec)


def cascade(small, large, threshold):
    """Returns (record used, latency, escalated, answered). answered=False means the system abstains."""
    if passes(small, threshold):
        return small, small["seconds"] or 0.0, False, True
    latency = (small["seconds"] or 0.0) + (large["seconds"] or 0.0)
    return large, latency, True, passes(large, threshold)


def mean(xs):
    xs = list(xs)
    return statistics.mean(xs) if xs else 0.0


def ci(values):
    return list(M.bootstrap_ci(list(values))) if values else [0.0, 0.0]


def summarize(rows, label):
    """rows: list of (item, rec, latency, escalated). Every metric, per benchmark and pooled."""
    by_source = defaultdict(list)
    for item, rec, lat, esc in rows:
        by_source[item["source"]].append((item, rec, lat, esc))
    out = {"system": label, "n": len(rows)}
    for source, rs in sorted(by_source.items()):
        vals = [primary(r, source) for _, r, _, _ in rs]
        out[source] = {"n": len(rs), "official_metric": M.primary_metric(source), "score": mean(vals), "ci95": ci(vals),
                       "anls": mean(r["anls"] for _, r, _, _ in rs), "relaxed_acc": mean(r["relaxed_acc"] for _, r, _, _ in rs),
                       "em": mean(r["em"] for _, r, _, _ in rs), "f1": mean(r["f1"] for _, r, _, _ in rs)}
    allv = [primary(r, it["source"]) for it, r, _, _ in rows]
    out["macro_official"] = mean(out[s]["score"] for s in by_source)       # equal weight per benchmark
    out["pooled_official"] = {"score": mean(allv), "ci95": ci(allv)}
    lats = [lat for _, _, lat, _ in rows if lat]
    out["latency_mean_s"] = mean(lats) if lats else None
    out["latency_p50_s"] = statistics.median(lats) if lats else None
    out["latency_p95_s"] = sorted(lats)[int(0.95 * (len(lats) - 1))] if lats else None
    out["escalation_rate"] = mean(1.0 if e else 0.0 for *_, e in rows)
    return out


def verifier_metrics(items, small, large, ids, threshold):
    """The cascade and its verifier at one threshold, on the given item ids."""
    n = len(ids)
    esc = abstain = 0
    correct_answered = answered = 0
    s_accept_wrong = s_accept = s_reject_right = s_reject = s_wrong = s_wrong_rejected = 0
    final_conf, final_ok, lat_c, lat_s, lat_l = [], [], [], [], []
    for i in ids:
        src = items[i]["source"]
        s, l = small[i], large[i]
        used, lat, escalated, ok = cascade(s, l, threshold)
        s_right = right(s, src)
        s_pass = passes(s, threshold)
        s_wrong += 0 if s_right else 1
        if s_pass:
            s_accept += 1
            s_accept_wrong += 0 if s_right else 1
        else:
            s_reject += 1
            s_reject_right += 1 if s_right else 0
            s_wrong_rejected += 0 if s_right else 1
        esc += 1 if escalated else 0
        if ok:
            answered += 1
            correct_answered += 1 if right(used, src) else 0
        else:
            abstain += 1
        final_conf.append(conf_of(used))
        final_ok.append(right(used, src))
        lat_c.append(lat); lat_s.append(s["seconds"] or 0.0); lat_l.append(l["seconds"] or 0.0)
    cov, risk, aurc = M.risk_coverage(final_conf, final_ok)
    oracle, rand = M.aurc_reference(final_ok)
    acc_small = mean(right(small[i], items[i]["source"]) for i in ids)
    acc_large = mean(right(large[i], items[i]["source"]) for i in ids)
    acc_casc = mean(final_ok)
    return {
        "threshold": threshold, "n": n,
        "escalation_rate": esc / n, "abstention_rate": abstain / n, "coverage": answered / n,
        "accepted_answer_precision": correct_answered / answered if answered else None,
        "verifier_false_reject_rate": s_reject_right / s_reject if s_reject else None,      # 3B answers rejected that were actually right
        "verifier_false_accept_rate": s_accept_wrong / s_accept if s_accept else None,      # 3B answers accepted that were wrong
        "wrong_3b_answers_caught": s_wrong_rejected / s_wrong if s_wrong else None,
        "accuracy_small": acc_small, "accuracy_large": acc_large, "accuracy_cascade": acc_casc,
        "cascade_gain_over_small": acc_casc - acc_small, "cascade_gap_to_large": acc_casc - acc_large,
        "latency_small_s": mean(lat_s), "latency_large_s": mean(lat_l), "latency_cascade_s": mean(lat_c),
        "added_latency_vs_small_s": mean(lat_c) - mean(lat_s), "latency_saved_vs_large_s": mean(lat_l) - mean(lat_c),
        "aurc": aurc, "aurc_oracle": oracle, "aurc_random": rand,
        "selective_accuracy": M.selective_accuracy(final_conf, final_ok),
    }


def cmd_report(args):
    items = {it["id"]: it for it in load_items(args.data)}
    models = list(dict.fromkeys(args.models + [args.small, args.large]))
    logs = {m: read_log(log_path(args.tag, m)) for m in models}
    common = [i for i in items if all(i in logs[m] for m in models)]
    if not common:
        raise SystemExit("No items have results for every model yet -- run `evaluate.py run` first.")
    calib = [i for i in common if fold(i) == "calib"]
    test = [i for i in common if fold(i) == "test"]
    small, large = logs[args.small], logs[args.large]

    # -- threshold: the cheapest one whose calibration-fold accuracy is within `tolerance` of always using the large model
    large_acc = mean(right(large[i], items[i]["source"]) for i in calib) if calib else 0.0
    sweep_calib = [(t, mean(right(cascade(small[i], large[i], t)[0], items[i]["source"]) for i in calib) if calib else 0.0) for t in THRESHOLDS]
    feasible = [t for t, acc in sweep_calib if acc >= large_acc - args.tolerance]
    chosen = args.threshold if args.threshold is not None else (min(feasible) if feasible else 1.0)

    def rows_for(ids, system):
        rows = []
        for i in ids:
            if system == "cascade":
                rec, lat, esc, _ = cascade(small[i], large[i], chosen)
            elif system == "oracle":
                src = items[i]["source"]
                small_better = primary(small[i], src) >= primary(large[i], src)
                rec = small[i] if small_better else large[i]
                lat = (small[i]["seconds"] or 0) + (0 if small_better else (large[i]["seconds"] or 0))
                esc = not small_better
            else:
                rec, lat, esc = logs[system][i], logs[system][i]["seconds"], False
            rows.append((items[i], rec, lat, esc))
        return rows

    systems = models + ["cascade", "oracle"]
    results = {s: summarize(rows_for(test, s), s) for s in systems}

    def vec(system):
        return [primary(r, it["source"]) for it, r, _, _ in rows_for(test, system)]
    pairs = [(args.large, args.small), ("cascade", args.small), (args.large, "cascade")]
    pairs += [(args.large, m) for m in models if m not in (args.large, args.small)]
    significance = {f"{a}_beats_{b}": M.paired_bootstrap_pvalue(vec(a), vec(b)) for a, b in pairs}

    verifier = verifier_metrics(items, small, large, test, chosen)
    sweep = [verifier_metrics(items, small, large, test, t) for t in THRESHOLDS]

    # -- selective prediction / calibration for every single model and the cascade (real token probabilities only)
    selective, calibration = {}, {}
    for name in models + ["cascade"]:
        recs = rows_for(test, name)
        confs, oks = [conf_of(r) for _, r, _, _ in recs], [right(r, it["source"]) for it, r, _, _ in recs]
        cov, risk, aurc = M.risk_coverage(confs, oks)
        oracle, rand = M.aurc_reference(oks)
        selective[name] = {"aurc": aurc, "aurc_oracle": oracle, "aurc_random": rand, "accuracy": mean(oks),
                           "selective_accuracy": M.selective_accuracy(confs, oks)}
        real = sum(1 for _, r, _, _ in recs if r["confidence"] is not None) / max(1, len(recs))
        calibration[name] = {"ece": M.expected_calibration_error(confs, [1.0 if o else 0.0 for o in oks]) if real >= 0.9 else None,
                             "share_with_token_probabilities": real}

    report = {"tag": args.tag, "n_common": len(common), "n_calib": len(calib), "n_test": len(test), "small": args.small, "large": args.large,
              "chosen_threshold": chosen, "tolerance": args.tolerance, "results": results, "significance_p": significance,
              "verifier": verifier, "selective": selective, "calibration": calibration, "sweep_test": sweep,
              "sweep_calibration": sweep_calib, "models": models}
    out_dir = os.path.join("runs", args.tag)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    print(render_markdown(report))


def fmt(x, pct=False, nd=3):
    if x is None:
        return "-"
    return f"{x * 100:.1f}%" if pct else f"{x:.{nd}f}"


def render_markdown(r):
    res = r["results"]
    sources = sorted({k for s in res.values() for k, v in s.items() if isinstance(v, dict) and "official_metric" in v})
    lines = [f"# Evaluation report: {r['tag']}", "",
             f"Items with results from every model: {r['n_common']} (calibration fold {r['n_calib']}, test fold {r['n_test']}). "
             f"Cascade = {r['small']} first, then {r['large']} when the verifier rejects. Verifier threshold **{r['chosen_threshold']}** "
             f"(chosen on the calibration fold: cheapest threshold within {r['tolerance']} accuracy of always using the large model). All numbers below are on the test fold.", "",
             "## 1. Answer quality (official metric per benchmark; 95% bootstrap CI)", "",
             "| System | " + " | ".join(f"{s} ({res[next(iter(res))][s]['official_metric'].upper()})" for s in sources) + " | Macro mean | Latency p50 / p95 (s) |",
             "|---" * (len(sources) + 3) + "|"]
    for name, s in res.items():
        cells = [f"{s[src]['score']:.3f} [{s[src]['ci95'][0]:.3f}, {s[src]['ci95'][1]:.3f}]" if src in s else "-" for src in sources]
        lat = f"{s['latency_p50_s']:.1f} / {s['latency_p95_s']:.1f}" if s["latency_p50_s"] else "-"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {s['macro_official']:.3f} | {lat} |")
    lines += ["", "Oracle = per-question best of the two models (upper bound for any router).", "",
              "### All four metrics per benchmark", "", "| System | Benchmark | n | ANLS | Relaxed acc. | EM | Token F1 |", "|---|---|---|---|---|---|---|"]
    for name, s in res.items():
        for src in sources:
            if src in s:
                v = s[src]
                lines.append(f"| {name} | {src} | {v['n']} | {v['anls']:.3f} | {v['relaxed_acc']:.3f} | {v['em']:.3f} | {v['f1']:.3f} |")
    v = r["verifier"]
    lines += ["", f"## 2. Cascade and verifier (threshold {v['threshold']})", "",
              "| Metric | Value |", "|---|---|",
              f"| Escalation rate (3B answer failed verification, 7B used) | {fmt(v['escalation_rate'], True)} |",
              f"| Abstention rate (answer withheld: even the 7B failed verification) | {fmt(v['abstention_rate'], True)} |",
              f"| Accepted-answer precision (answers shown that are correct) | {fmt(v['accepted_answer_precision'], True)} |",
              f"| Verifier false-reject rate (rejected 3B answers that were correct) | {fmt(v['verifier_false_reject_rate'], True)} |",
              f"| Verifier false-accept rate (accepted 3B answers that were wrong) | {fmt(v['verifier_false_accept_rate'], True)} |",
              f"| Wrong 3B answers caught by the verifier | {fmt(v['wrong_3b_answers_caught'], True)} |",
              f"| Accuracy: 3B only / cascade / 7B only | {fmt(v['accuracy_small'], True)} / {fmt(v['accuracy_cascade'], True)} / {fmt(v['accuracy_large'], True)} |",
              f"| Cascade gain over 3B | {v['cascade_gain_over_small'] * 100:+.1f} points, at +{v['added_latency_vs_small_s']:.1f} s mean latency |",
              f"| Cascade vs 7B only | {v['cascade_gap_to_large'] * 100:+.1f} points, saving {v['latency_saved_vs_large_s']:.1f} s mean latency |",
              f"| Mean latency 3B / cascade / 7B (s) | {v['latency_small_s']:.1f} / {v['latency_cascade_s']:.1f} / {v['latency_large_s']:.1f} |", "",
              "### Risk-coverage (selective prediction): answer only the most confident questions", "",
              "| System | AURC (lower is better) | Oracle AURC | No-skill AURC | Acc @50% coverage | @80% | @100% |", "|---|---|---|---|---|---|---|"]
    for name, s in r["selective"].items():
        sa = s["selective_accuracy"]
        lines.append(f"| {name} | {s['aurc']:.4f} | {s['aurc_oracle']:.4f} | {s['aurc_random']:.4f} | {sa.get(0.5, 0):.3f} | {sa.get(0.8, 0):.3f} | {sa.get(1.0, 0):.3f} |")
    lines += ["", "### Calibration (ECE, only where confidence is a real token probability)", "", "| System | ECE | Answers with a token probability |", "|---|---|---|"]
    for name, c in r["calibration"].items():
        lines.append(f"| {name} | {fmt(c['ece'])} | {fmt(c['share_with_token_probabilities'], True)} |")
    lines += ["", "### Threshold sweep (test fold)", "", "| tau | Escalation | Abstention | Precision of shown answers | False-reject | Cascade acc. | Mean latency (s) |", "|---|---|---|---|---|---|---|"]
    for t in r["sweep_test"]:
        lines.append(f"| {t['threshold']} | {fmt(t['escalation_rate'], True)} | {fmt(t['abstention_rate'], True)} | {fmt(t['accepted_answer_precision'], True)} | "
                     f"{fmt(t['verifier_false_reject_rate'], True)} | {fmt(t['accuracy_cascade'], True)} | {t['latency_cascade_s']:.1f} |")
    lines += ["", "## Significance (paired bootstrap, one-sided p that A is not better than B)", ""]
    lines += [f"- {k.replace('_beats_', ' > ')}: p = {p:.3f}" for k, p in r["significance_p"].items()]
    return "\n".join(lines) + "\n"


# =============================================================================
# Does the real graph match the simulated cascade?
# =============================================================================
def cmd_graph_check(args):
    items = load_items(args.data)
    small, large = read_log(log_path(args.tag, args.small)), read_log(log_path(args.tag, args.large))
    ids = [it for it in items if it["id"] in small and it["id"] in large][: args.n]
    agree = 0
    for it in ids:
        res = g.run_query(it["question"], image_path=it["image"], use_retrieval=False, tiers=[args.small, args.large], use_cache=False)
        sim = cascade(small[it["id"]], large[it["id"]], g.CONFIDENCE_THRESHOLD)[0]
        same = res["candidate_answer"] == sim["answer"]
        agree += same
        print(f"{it['id']:<22} graph={res['candidate_answer']!r:<30} sim={sim['answer']!r:<30} {'OK' if same else 'DIFF'}  {res['timings']['total']:.0f}s")
    print(f"agreement: {agree}/{len(ids)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "graph-check"):
        s = sub.add_parser(name)
        s.add_argument("--data", default="eval_heldout/heldout.jsonl")
        s.add_argument("--tag", default="heldout")
        s.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
        s.add_argument("--small", default=SMALL, help="first-stage model of the cascade")
        s.add_argument("--large", default=LARGE, help="second-stage model of the cascade")
        s.add_argument("--limit", type=int)
        s.add_argument("--tolerance", type=float, default=0.01)
        s.add_argument("--threshold", type=float, default=None, help="fix the verifier threshold instead of choosing it")
        s.add_argument("--num-predict", type=int, default=64)
        s.add_argument("--max-pixels", type=int, default=None, help="force one image pixel budget for every model (default: each model's own)")
        s.add_argument("-n", type=int, default=10)
    a = p.parse_args()
    {"run": cmd_run, "report": cmd_report, "graph-check": cmd_graph_check}[a.cmd](a)
