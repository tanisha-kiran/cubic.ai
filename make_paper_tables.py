"""
Builds paper_results.md and paper_results.tex from the measurement files in runs/.
Anything that has not been measured is listed as NOT YET MEASURED with the command that produces it; nothing is invented.

    python make_paper_tables.py [--tag heldout]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "runs")


def load(*parts):
    path = os.path.join(R, *parts)
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def pct(x, nd=1):
    return "-" if x is None else f"{x * 100:.{nd}f}%"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def missing(what, how):
    return f"> **NOT YET MEASURED: {what}.** {how}\n"


def latex(caption, label, header, rows):
    cols = "l" + "r" * (len(header) - 1)
    body = "\n".join(" & ".join(str(c).replace("%", r"\%").replace("_", r"\_") for c in row) + r" \\" for row in rows)
    return (f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
            f"{' & '.join(h.replace('_', r'\_') for h in header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="heldout")
    args = ap.parse_args()
    out, tex = ["# Results for the paper", "", "Every number below was produced by a script in this repository from files in `runs/`. "
               "Sections marked NOT YET MEASURED have not been run; the command that produces them is given.", ""], []

    # ---------------------------------------------------------------- setup
    facts = load("facts", "facts.json")
    out += ["## 0. Experimental setup", ""]
    if facts:
        h = facts["hardware"]
        out += [f"- **Deployment hardware (CPU laptop):** {h.get('cpu')}, {h.get('physical_cores')} cores / {h.get('logical')} threads, {h.get('ram_gb')} GB RAM, no GPU; {h.get('platform')}.",
                f"- **Model sizes on disk:** " + ", ".join(f"{k} {v} GB" for k, v in facts["model_size_gb"].items() if v) + ".",
                f"- **Held-out benchmark:** {facts['datasets'].get('heldout', {}).get('items')} items, " + ", ".join(f"{v} {k}" for k, v in facts['datasets'].get('heldout', {}).get('by_source', {}).items())
                + "; training documents excluded at the document level (DocVQA/InfographicVQA validation splits and ChartQA train were the training pool; ChartQA *test* is used here).", ""]
    else:
        out += [missing("setup facts", "`python collect_facts.py`")]

    # ---------------------------------------------------------------- 1 + 2
    rep = load(args.tag, "report.json")
    out += ["## 1. Answer quality (official metric per benchmark)", ""]
    if rep:
        res = rep["results"]
        sources = sorted({k for s in res.values() for k, v in s.items() if isinstance(v, dict) and "official_metric" in v})
        header = ["System"] + [f"{s} ({res[next(iter(res))][s]['official_metric'].upper()})" for s in sources] + ["Macro mean", "p50 latency (s)"]
        rows = [[name] + [f"{s[src]['score']:.3f} [{s[src]['ci95'][0]:.3f}, {s[src]['ci95'][1]:.3f}]" if src in s else "-" for src in sources]
                + [f3(s["macro_official"]), f"{s['latency_p50_s']:.1f}" if s["latency_p50_s"] else "-"] for name, s in res.items()]
        out += [f"Test fold: {rep['n_test']} items (verifier threshold {rep['chosen_threshold']} chosen on a separate calibration fold of {rep['n_calib']}). 95% bootstrap intervals.", "", md(header, rows)]
        tex.append(latex("Answer quality on the held-out benchmark (official metric per dataset; ANLS for DocVQA and InfographicVQA, relaxed accuracy for ChartQA).", "tab:quality", header, rows))
        out += ["### All four metrics per benchmark", ""]
        rows = [[name, src, s[src]["n"], f3(s[src]["anls"]), f3(s[src]["relaxed_acc"]), f3(s[src]["em"]), f3(s[src]["f1"])] for name, s in res.items() for src in sources if src in s]
        out += [md(["System", "Benchmark", "n", "ANLS", "Relaxed acc.", "EM", "Token F1"], rows)]
        v = rep["verifier"]
        out += ["## 2. Cascade and verifier", ""]
        rows = [["Escalation rate", pct(v["escalation_rate"])], ["Abstention rate", pct(v["abstention_rate"])], ["Accepted-answer precision", pct(v["accepted_answer_precision"])],
                ["Verifier false-reject rate", pct(v["verifier_false_reject_rate"])], ["Verifier false-accept rate", pct(v["verifier_false_accept_rate"])],
                ["Wrong 3B answers caught", pct(v["wrong_3b_answers_caught"])],
                ["Accuracy 3B / cascade / 7B", f"{pct(v['accuracy_small'])} / {pct(v['accuracy_cascade'])} / {pct(v['accuracy_large'])}"],
                ["Cascade gain over 3B", f"{v['cascade_gain_over_small'] * 100:+.1f} points for +{v['added_latency_vs_small_s']:.1f} s"],
                ["Cascade vs 7B only", f"{v['cascade_gap_to_large'] * 100:+.1f} points, {v['latency_saved_vs_large_s']:.1f} s faster"]]
        out += [md(["Metric", f"Value (threshold {v['threshold']})"], rows)]
        tex.append(latex("Cascade and verifier behaviour on the held-out test fold.", "tab:cascade", ["Metric", "Value"], rows))
        rows = [[n, f"{s['aurc']:.4f}", f"{s['aurc_oracle']:.4f}", f"{s['aurc_random']:.4f}", f3(s["selective_accuracy"].get("0.5") or s["selective_accuracy"].get(0.5)), f3(s["selective_accuracy"].get("0.8") or s["selective_accuracy"].get(0.8))]
                for n, s in rep["selective"].items()]
        out += ["**Risk-coverage** (answer only the most confident questions; lower AURC is better):", "", md(["System", "AURC", "Oracle", "No-skill", "Acc@50% cov.", "Acc@80% cov."], rows)]
        rows = [[n, f3(c["ece"]), pct(c["share_with_token_probabilities"], 0)] for n, c in rep["calibration"].items()]
        out += ["**Calibration** (ECE; computed only because confidences are real token probabilities):", "", md(["System", "ECE", "Answers with a token probability"], rows)]
        sweep = [[t["threshold"], pct(t["escalation_rate"]), pct(t["abstention_rate"]), pct(t["accepted_answer_precision"]), pct(t["verifier_false_reject_rate"]), pct(t["accuracy_cascade"]), f"{t['latency_cascade_s']:.1f}"] for t in rep["sweep_test"]]
        out += ["**Threshold sweep:**", "", md(["tau", "Escalation", "Abstention", "Precision shown", "False-reject", "Cascade acc.", "Latency (s)"], sweep)]
    else:
        out += [missing("answer quality, cascade, verifier, calibration", "Needs a GPU: run `kaggle_metrics.ipynb`, download `results.zip`, unpack it into `runs/`, then `python evaluate.py report ...` (the notebook prints the exact command).")]

    # ---------------------------------------------------------------- 3 faithfulness + 8 robustness (text QA)
    tq = load("textqa", "summary.json")
    out += ["## 3. Faithfulness, hallucination and abstention (text-native PDFs, full pipeline)", ""]
    if tq:
        keys = [("em", "EM (answerable)", True), ("f1", "Token F1 (answerable)", True), ("abstention_correctness", "Abstention correctness (unanswerable)", True),
                ("false_abstain_rate", "False abstention (answerable)", True), ("answer_not_in_document_rate", "Unsupported-answer rate (not in document)", True),
                ("writer_unsupported_figures_rate", "Answers with figures absent from the evidence", True), ("accepted_answer_precision", "Accepted-answer precision", True),
                ("flagged_but_correct_rate", "Verifier false-reject", True), ("wrong_answers_flagged", "Wrong answers flagged", True), ("latency_p50_s", "Latency p50 (s)", False)]
        tags = list(tq)
        rows = [[label] + [("-" if tq[t].get(k) is None else (pct(tq[t][k]) if is_pct else f"{tq[t][k]:.2f}")) for t in tags] for k, label, is_pct in keys]
        out += [md(["Metric"] + tags, rows)]
        tex.append(latex("Question answering, abstention and faithfulness on text-native PDFs (SQuAD v2 articles rendered as PDFs).", "tab:textqa", ["Metric"] + tags, rows))
    else:
        out += [missing("faithfulness / abstention / robustness", "Needs a GPU: part of `kaggle_metrics.ipynb` (`eval_textqa.py run ...`).")]
    out += ["**Hallucination caught rate** (needs about 100 hand-labelled answers): "
            "`python faithfulness_labels.py export --tag <tag>`, fill the last column of the CSV, then `python faithfulness_labels.py score --tag <tag>`.", ""]
    for tag in (tq or {}):
        h = load("textqa", f"hallucination_{tag}.json")
        if h:
            out += [f"- `{tag}`: {h['human_hallucinated']} of {h['labelled']} labelled answers were hallucinations; the system caught {pct(h['hallucination_caught_rate'])}, false-alarm rate {pct(h['false_alarm_rate'])}.", ""]

    out += ["## 8. Robustness to question noise", ""]
    if tq and "sov" in tq and any(t.startswith("sov_") for t in tq):
        base = tq["sov"]
        rows = [[t, pct(tq[t].get("f1")), f"{(tq[t].get('f1', 0) - base.get('f1', 0)) * 100:+.1f}", pct(tq[t].get("abstention_correctness")), f"{(tq[t].get('abstention_correctness', 0) - base.get('abstention_correctness', 0)) * 100:+.1f}"]
                for t in tq if t.startswith("sov")]
        out += [md(["Condition", "F1", "change (points)", "Abstention correctness", "change (points)"], rows)]
    else:
        out += [missing("paraphrase / ASR-noise robustness", "`eval_textqa.py run --perturb asr_typo|asr_drop|paraphrase` (GPU, in the notebook).")]

    # ---------------------------------------------------------------- 4 retrieval
    ret = load("retrieval", "results.json")
    out += ["## 4. Retrieval (text-native PDFs)", ""]
    if ret:
        c = ret["corpus"]
        out += [f"{c['articles']} Wikipedia articles from SQuAD v2 rendered as {c['pages']} PDF pages and ingested by the product's own pipeline; {c['queries']} answerable questions; "
                f"gold evidence is the chunk containing the text around the answer (labelled automatically from answer offsets). Embedding model: {c['embedding_model']}. "
                "Evaluated on text-native PDFs because scanned/image pages have no text layer to retrieve from.", ""]
        for scope, label in (("doc", "Inside one selected document (how the app is used)"), ("all", "Across the whole corpus")):
            rows = []
            for vname, vres in ret["variants"].items():
                for method in ("dense", "bm25", "hybrid"):
                    s = vres["scores"][f"{scope}/{method}"]
                    rows.append([vname, method, f3(s["recall@1"]), f3(s["recall@3"]), f3(s["recall@5"]), f3(s["mrr"]), f3(s["ndcg@5"])])
            out += [f"**{label}**", "", md(["Chunking", "Method", "R@1", "R@3", "R@5", "MRR", "nDCG@5"], rows)]
            if scope == "doc":
                tex.append(latex("Retrieval on text-native PDFs, inside one selected document.", "tab:retrieval", ["Chunking", "Method", "R@1", "R@3", "R@5", "MRR", "nDCG@5"], rows))
    else:
        out += [missing("retrieval", "`python eval_retrieval.py`")]

    # ---------------------------------------------------------------- 5 audio
    asr = load("asr", "results.json")
    out += ["## 5. Speech recognition", ""]
    if asr:
        d = asr["data"]
        out += [f"{d['utterances']} random LibriSpeech test-clean utterances ({d['audio_minutes']} min), transcribed by the app's own code path (faster-whisper, int8, {asr['setup']['cpu_threads']} CPU threads, beam 1, VAD).", ""]
        rows = [[k, pct(v["wer"], 2), f"{v['substitutions']}/{v['deletions']}/{v['insertions']}", v["reference_words"], f"{v['real_time_factor']:.2f}", f"{v['latency_p50_s']:.2f}", f"{v['latency_p95_s']:.2f}"] for k, v in asr["models"].items()]
        out += [md(["Whisper size", "WER", "Sub/Del/Ins", "Ref. words", "Real-time factor", "p50 (s)", "p95 (s)"], rows)]
        tex.append(latex("Speech recognition on LibriSpeech test-clean (CPU, int8).", "tab:asr", ["Whisper size", "WER", "S/D/I", "Words", "RTF", "p50 (s)", "p95 (s)"], [r[:3] + r[3:5] + r[5:] for r in rows]))
    else:
        out += [missing("speech recognition", "`python eval_asr.py`")]
    out += [missing("downstream QA accuracy on ASR transcripts", "Needs spoken questions with reference answers (e.g. text-to-speech of SQuAD questions, then ASR, then the pipeline). Not built yet.")]

    # ---------------------------------------------------------------- 6 efficiency
    out += ["## 6. Efficiency and deployment", ""]
    any_eff = False
    for label, name in (("CPU laptop (the deployment target)", "efficiency_cpu"), ("GPU machine", "efficiency_gpu")):
        eff = load(name, "results.json")
        if eff:
            any_eff = True
            hw = eff["hardware"]
            out += [f"**{label}:** {hw.get('cpu')}, {hw.get('ram_gb')} GB RAM" + (f", GPU {hw['gpu']}" if hw.get("gpu") else "") + f"; Ollama {hw.get('ollama_version')}.", ""]
            rows = [[k, v["model"], f"{v['cold_total_s']:.1f}", f"{v['warm_p50_s']:.1f}", f"{v['warm_p95_s']:.1f}", f"{v['decode_tokens_per_s'] or 0:.1f}", f"{v['prefill_tokens_per_s'] or 0:.0f}", v["prompt_tokens"], v["peak_server_rss_gb"] or "-"] for k, v in eff["configs"].items()]
            out += [md(["Config", "Model", "Cold (s)", "Warm p50 (s)", "Warm p95 (s)", "Decode tok/s", "Prefill tok/s", "Prompt tokens", "Peak RAM (GB)"], rows)]
    out += [("" if any_eff else missing("latency, throughput, memory", "`python bench_efficiency.py --out runs/efficiency_cpu` on the laptop (about 15-25 minutes of CPU) and in the notebook for the GPU.")), ""]

    # ---------------------------------------------------------------- 7 training
    out += ["## 7. Training", ""]
    tr = (facts or {}).get("training")
    if tr:
        cfg = tr["config"]
        out += [f"- QLoRA on `{cfg.get('MODEL_ID')}`: rank {cfg.get('LORA_R')}, alpha {cfg.get('LORA_ALPHA')}, learning rate {cfg.get('LEARNING_RATE')}, {cfg.get('NUM_EPOCHS')} epochs planned, gradient accumulation {cfg.get('GRAD_ACCUM_STEPS')}, target modules {', '.join(cfg.get('target_modules', []))}.",
                f"- **Trainable parameters:** {tr.get('trainable_params'):,} of {tr.get('total_params'):,} ({tr.get('trainable_percent')}%).", ""]
        if tr.get("logged_epochs"):
            p = tr.get("progress_when_saved", {})
            out += [f"- **Logged in the saved notebook:** {', '.join(f'epoch {e['epoch']}: train loss {e['train_loss']}, validation loss {e['validation_loss']}' for e in tr['logged_epochs'])}; "
                    f"the run was at step {p.get('step')}/{p.get('of')} after {p.get('elapsed')} when saved, so this file records one epoch only.", ""]
    out += [missing("loss curves before/after the label-masking fix, and seed variance (at least 3 seeds)",
                    "The masking fix is written (`training/fixed_dataset_cell.py`) but has not been trained. At the speed recorded in the notebook (about 47 s per optimizer step) one epoch of 600 examples is about 2 h, so 3 seeds x 2 variants x 1 epoch is about 12 GPU hours. The three earlier runs mentioned in the project notes are not in the files available here.")]

    # ---------------------------------------------------------------- 9 privacy
    out += ["## 9. Privacy: zero network egress", ""]
    eg, ctl, watch = load("privacy", "egress.json"), load("privacy", "egress_control.json"), load("privacy", "watch.json")
    if eg:
        py, osl = eg["python_level"], eg["os_level"]
        out += [f"Whole-product workload ({eg['workload_steps_completed']} steps: model loading, ingesting 8 file types, indexing, search, speech transcription, fact/advice/summary answering, streaming, web API) with a socket guard installed before any import:", "",
                md(["Check", "Result"], [["External connection attempts (Python level)", py["external_connection_attempts"]], ["External DNS lookups", py["external_dns_lookups"]],
                                         ["Local (loopback) connections allowed", py["local_connections_allowed"]], ["External connections in the OS connection table", len(osl["external_connections_seen"])],
                                         ["OS samples taken", osl["connection_table_samples"]]])]
        if ctl:
            out += [f"Negative control (online model checks re-enabled): the guard recorded {ctl['python_level']['external_connection_attempts']} connection attempts and {ctl['python_level']['external_dns_lookups']} DNS lookups ({', '.join(ctl['python_level']['external_hosts_attempted'][:3])}), so the guard can detect egress.", ""]
        out += ["Scope: this covers the application and its libraries. The language models run in a separate program (Ollama); its egress is checked with `python egress_check.py --watch-processes ollama llama-server` while questions are asked, and by repeating the whole workload with the network disabled.", ""]
    else:
        out += [missing("egress test", "`python egress_check.py`")]
    if watch:
        out += [f"Model-server watch ({', '.join(watch['processes_seen']) or 'no processes found'}, {watch['samples']} samples): external connections seen = {len(watch['external_connections'])}" + (f" ({', '.join(watch['external_connections'])})" if watch["external_connections"] else "") + ".", ""]
    else:
        out += [missing("model-server egress while answering", "Run `python egress_check.py --watch-processes ollama llama-server --seconds 180` and ask a few questions in the app meanwhile.")]

    open(os.path.join(ROOT, "paper_results.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    open(os.path.join(ROOT, "paper_results.tex"), "w", encoding="utf-8").write("% generated by make_paper_tables.py (needs \\usepackage{booktabs})\n\n" + "\n".join(tex))
    print("written: paper_results.md, paper_results.tex")


if __name__ == "__main__":
    main()
