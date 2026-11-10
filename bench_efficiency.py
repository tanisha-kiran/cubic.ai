"""
Efficiency of the deployed models through Ollama: cold-start and warm latency (p50/p95), throughput in tokens per
second, peak memory, model sizes on disk, and the hardware it ran on. Works on a CPU laptop and on a GPU machine,
so the two can be compared in the paper.

    python bench_efficiency.py                                   # all four configurations, 5 warm runs each
    python bench_efficiency.py --runs 3 --only text3b text7b     # cheaper
Configurations (each is a prompt shape the app really sends):
    text3b   qwen2.5vl:3b answering a question from ~400 tokens of text
    text7b   the reasoner (sovereign-qwen) answering the same question from the same text
    image3b  qwen2.5vl:3b reading a page image (the 3B image budget)
    image7b  the reasoner reading a page image (512x512 training budget)
Cold = the first call after the model was unloaded (includes loading it from disk). Warm = the model is resident.
Prompt-processing speed (prefill) and generation speed (decode) come from Ollama's own counters.
"""
import offline  # noqa: F401

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import requests  # noqa: E402

import agentic_graph as g  # noqa: E402

PARAGRAPH = ("The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France. They were "
             "descended from Norse raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo, agreed to swear fealty "
             "to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish "
             "populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural "
             "and ethnic identity of the Normans emerged initially in the first half of the 10th century, and it continued to evolve over the "
             "succeeding centuries. Their descendants conquered England in 1066 under William the Conqueror, and established kingdoms in "
             "southern Italy and Sicily during the same period.")
QUESTION = "Who was the leader of the Norse raiders who swore fealty to King Charles III?"


def hardware():
    info = {"platform": platform.platform(), "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    try:
        if os.name == "nt":
            cmd = ("$c = Get-CimInstance Win32_Processor | Select-Object -First 1; "
                   "[pscustomobject]@{cpu=$c.Name; physical_cores=$c.NumberOfCores; logical=$c.NumberOfLogicalProcessors; base_clock_mhz=$c.MaxClockSpeed; "
                   "ram_gb=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)} | ConvertTo-Json -Compress")
            info.update(json.loads(subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60).stdout))
        else:
            cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
            ram = next((int(l.split()[1]) / 1048576 for l in open("/proc/meminfo") if l.startswith("MemTotal")), 0)
            info.update({"cpu": cpu, "ram_gb": round(ram, 1)})
    except Exception as error:
        info["cpu_error"] = str(error)
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
            info["gpu"] = gpu
        except Exception:
            pass
    try:
        info["ollama_version"] = requests.get("http://localhost:11434/api/version", timeout=3).json().get("version")
    except Exception:
        info["ollama_version"] = None
    info["threads_per_request"] = g.NUM_THREAD
    return info


def model_disk_sizes(models):
    import package_models as pm
    out = {}
    for m in models:
        try:
            root = pm.ollama_dir([m])
            out[m] = round(sum(os.path.getsize(os.path.join(root, "blobs", b)) for b in pm.blobs_of(root, m)) / 1e9, 2)
        except Exception:
            out[m] = None
    return out


class MemorySampler(threading.Thread):
    """Peak resident memory of the model-server processes (and peak GPU memory) while a configuration runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag, self.peak_rss, self.peak_vram = False, 0, 0
        try:
            import psutil
            self.psutil = psutil
        except Exception:
            self.psutil = None

    def run(self):
        while not self.stop_flag:
            if self.psutil:
                total = 0
                for p in self.psutil.process_iter(["name", "memory_info"]):
                    if (p.info["name"] or "").lower().startswith(("ollama", "llama-server", "ollama_llama_server")):
                        total += p.info["memory_info"].rss
                self.peak_rss = max(self.peak_rss, total)
            if shutil.which("nvidia-smi"):
                try:
                    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.split()
                    self.peak_vram = max(self.peak_vram, max(int(x) for x in used))
                except Exception:
                    pass
            time.sleep(0.5)


def unload(model):
    try:
        requests.post(g.OLLAMA_URL, json={"model": model, "keep_alive": 0}, timeout=120)
        time.sleep(1.5)
    except Exception:
        pass


def one_call(model, prompt, image):
    t = time.perf_counter()
    raw, conf, secs = g.call_ollama(model, prompt, image, 40)
    s = dict(g.LAST_STATS)
    gen_tps = s["eval_count"] / (s["eval_duration"] / 1e9) if s.get("eval_count") and s.get("eval_duration") else None
    pre_tps = s["prompt_eval_count"] / (s["prompt_eval_duration"] / 1e9) if s.get("prompt_eval_count") and s.get("prompt_eval_duration") else None
    return {"seconds": secs, "load_s": (s.get("load_duration") or 0) / 1e9, "prompt_tokens": s.get("prompt_eval_count"), "gen_tokens": s.get("eval_count"),
            "prefill_tok_s": pre_tps, "decode_tok_s": gen_tps, "answer": raw.strip()[:60]}


def pct(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=["text3b", "text7b", "image3b", "image7b"])
    ap.add_argument("--image", default=None, help="a page image to read (default: first held-out DocVQA page)")
    ap.add_argument("--out", default=os.path.join("runs", "efficiency"))
    args = ap.parse_args()

    image = args.image
    if image is None:
        for rec in (json.loads(l) for l in open(os.path.join(ROOT, "eval_heldout", "heldout.jsonl"), encoding="utf-8")):
            if rec["source"] == "docvqa" and os.path.exists(os.path.join(ROOT, rec["image"])):
                image = os.path.join(ROOT, rec["image"])
                break
    text_prompt_3b = g.build_prompt(QUESTION, PARAGRAPH, "extractive", has_image=False, model=g.VL_SMALL)
    text_prompt_7b = g.build_prompt(QUESTION, PARAGRAPH, "extractive", has_image=False, model=g.VL_LARGE)
    image_q = "What is the title of this document?"
    configs = {"text3b": (g.VL_SMALL, text_prompt_3b, None), "text7b": (g.VL_LARGE, text_prompt_7b, None),
               "image3b": (g.VL_SMALL, g.build_prompt(image_q, "", "extractive", has_image=True, model=g.VL_SMALL), image),
               "image7b": (g.VL_LARGE, g.build_prompt(image_q, "", "extractive", has_image=True, model=g.VL_LARGE), image)}
    report = {"hardware": hardware(), "model_size_gb": model_disk_sizes([g.VL_SMALL, g.VL_LARGE]), "runs_per_config": args.runs, "configs": {}}
    print("hardware:", json.dumps(report["hardware"]))
    for name in args.only:
        model, prompt, img = configs[name]
        sampler = MemorySampler()
        sampler.start()
        unload(model)
        cold = one_call(model, prompt, img)
        warm = [one_call(model, prompt, img) for _ in range(args.runs)]
        sampler.stop_flag = True
        secs = [w["seconds"] for w in warm]
        decode = [w["decode_tok_s"] for w in warm if w["decode_tok_s"]]
        prefill = [w["prefill_tok_s"] for w in warm if w["prefill_tok_s"]]
        report["configs"][name] = {
            "model": model, "cold_total_s": cold["seconds"], "cold_model_load_s": cold["load_s"],
            "warm_p50_s": pct(secs, 0.5), "warm_p95_s": pct(secs, 0.95), "warm_mean_s": statistics.mean(secs),
            "decode_tokens_per_s": statistics.mean(decode) if decode else None, "prefill_tokens_per_s": statistics.mean(prefill) if prefill else None,
            "prompt_tokens": warm[0]["prompt_tokens"], "generated_tokens": warm[0]["gen_tokens"],
            "peak_server_rss_gb": round(sampler.peak_rss / 1e9, 2) if sampler.peak_rss else None, "peak_gpu_mb": sampler.peak_vram or None,
            "sample_answer": warm[0]["answer"]}
        c = report["configs"][name]
        print(f"[{name:<8}] cold {c['cold_total_s']:.1f}s (load {c['cold_model_load_s']:.1f}s) | warm p50 {c['warm_p50_s']:.1f}s p95 {c['warm_p95_s']:.1f}s | "
              f"decode {c['decode_tokens_per_s'] or 0:.1f} tok/s, prefill {c['prefill_tokens_per_s'] or 0:.1f} tok/s | prompt {c['prompt_tokens']} tok | "
              f"peak RAM {c['peak_server_rss_gb']} GB peak GPU {c['peak_gpu_mb']} MB | {c['sample_answer']!r}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump(report, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    print("written:", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
