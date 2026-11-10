"""
Collects the facts a paper's setup section needs, from files that already exist (no model is run):
hardware, model sizes on disk, dataset composition, the held-out set's provenance, software versions, and the
training run recorded in a Kaggle notebook (trainable parameters, configuration, logged losses, progress).

    python collect_facts.py --notebook "C:/Users/.../train-qlora-quick600.ipynb"
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def training_facts(path):
    nb = json.load(open(path, encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    cfg = {}
    for key in ("MODEL_ID", "NUM_EPOCHS", "LEARNING_RATE", "LORA_R", "LORA_ALPHA", "GRAD_ACCUM_STEPS"):
        m = re.search(rf"^{key}\s*=\s*(.+?)\s*$", code, re.M)
        if m:
            cfg[key] = m.group(1).strip().strip('"')
    for key, pattern in (("per_device_train_batch_size", r"per_device_train_batch_size=(\d+)"), ("optimizer", r'optim="([^"]+)"'),
                         ("lora_dropout", r"lora_dropout=([0-9.]+)"), ("max_pixels", r"max_pixels=(\d+ \* \d+)"), ("bf16", r"bf16=(\w+)"),
                         ("gradient_checkpointing", r"gradient_checkpointing=(\w+)")):
        m = re.search(pattern, code)
        if m:
            cfg[key] = m.group(1)
    cfg["target_modules"] = re.findall(r'"(\w+_proj)"', code)[:7]
    text = ""
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if "text" in o:
                text += "".join(o["text"]) + "\n"
            for k, v in o.get("data", {}).items():
                if k in ("text/plain", "text/html"):
                    text += (re.sub(r"<[^>]+>", " ", "".join(v) if isinstance(v, list) else str(v))) + "\n"
    facts = {"notebook": os.path.basename(path), "config": cfg}
    m = re.search(r"trainable params: ([\d,]+) \|\| all params: ([\d,]+) \|\| trainable%: ([\d.]+)", text)
    if m:
        facts["trainable_params"] = int(m.group(1).replace(",", ""))
        facts["total_params"] = int(m.group(2).replace(",", ""))
        facts["trainable_percent"] = float(m.group(3))
    prog = re.search(r"\[(\d+)/(\d+)\s+([\d:]+)", text)
    if prog:
        facts["progress_when_saved"] = {"step": int(prog.group(1)), "of": int(prog.group(2)), "elapsed": prog.group(3)}
    rows = re.findall(r"\b(\d+)\s+([0-9]+\.[0-9]+)\s+([0-9]+\.[0-9]+)\b", text.split("Training Loss", 1)[-1]) if "Training Loss" in text else []
    facts["logged_epochs"] = [{"epoch": int(e), "train_loss": float(t), "validation_loss": float(v)} for e, t, v in rows]
    return facts


def dataset_facts():
    out = {}
    for name in ("multimodal_train.jsonl", os.path.join("iteration_2_multimodal_4k", "quick_train_600.jsonl"), "multimodal_eval_20.jsonl"):
        path = os.path.join(ROOT, name)
        if os.path.exists(path):
            ids = [json.loads(l)["id"] for l in open(path, encoding="utf-8")]
            out[name] = {"items": len(ids), "by_source": dict(Counter(i.split("_")[0] for i in ids))}
    held = os.path.join(ROOT, "eval_heldout", "heldout.jsonl")
    if os.path.exists(held):
        rows = [json.loads(l) for l in open(held, encoding="utf-8")]
        out["heldout"] = {"items": len(rows), "by_source": dict(Counter(r["source"] for r in rows))}
        prov = held.replace(".jsonl", "_provenance.json")
        if os.path.exists(prov):
            out["heldout"]["provenance"] = json.load(open(prov))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default=os.path.expanduser("~/Downloads/train-qlora-quick600.ipynb"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "facts"))
    args = ap.parse_args()
    import bench_efficiency as be
    import agentic_graph as g
    facts = {"hardware": be.hardware(), "model_size_gb": be.model_disk_sizes([g.VL_SMALL, g.VL_LARGE, "qwen2.5:3b"]), "datasets": dataset_facts()}
    if os.path.exists(args.notebook):
        facts["training"] = training_facts(args.notebook)
    lock = os.path.join(ROOT, "requirements.lock.txt")
    if os.path.exists(lock):
        wanted = ("torch", "transformers", "sentence-transformers", "qdrant-client", "langgraph", "faster-whisper", "pymupdf", "fastapi", "numpy")
        facts["software"] = {l.split("==")[0]: l.strip().split("==")[1] for l in open(lock) if "==" in l and l.split("==")[0].lower() in wanted}
    os.makedirs(args.out, exist_ok=True)
    json.dump(facts, open(os.path.join(args.out, "facts.json"), "w"), indent=2)
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
