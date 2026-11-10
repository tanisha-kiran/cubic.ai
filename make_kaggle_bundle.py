"""
Builds everything needed to run the GPU part of the metrics on Kaggle:

  kaggle_upload/cubic_ai_eval.zip     the code, the held-out benchmark (images included) and the logo/front-end files
  kaggle_upload/kaggle_metrics.ipynb  the notebook that runs every GPU-dependent measurement and zips the results
  kaggle_upload/README.txt            the exact steps

    python make_kaggle_bundle.py
The two GGUF model files (sovereign-qwen-Q4_K_M.gguf and mmproj-f16.gguf, about 6 GB) are not in the zip: upload them
once as a separate Kaggle dataset (you already did this for training).
"""
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "kaggle_upload")

CODE = ["agentic_graph.py", "app_backend.py", "auth.py", "bench_efficiency.py", "check_qa.py", "collect_facts.py", "egress_check.py", "eval_asr.py",
        "eval_retrieval.py", "eval_textqa.py", "evaluate.py", "faithfulness_labels.py", "hardware_profile.py", "make_cert.py", "make_paper_tables.py",
        "manage_users.py", "metrics.py", "offline.py", "package_models.py", "process_audio.py", "process_backend.py", "process_office.py", "qdrant_vault.py",
        "robustness.py", "speech.py", "squad_corpus.py", "verify_install.py", "frontend_quietly.html", "Modelfile.sovereign", "requirements.txt",
        "requirements-dev.txt", "sample_invoice.pdf", "test_audio.wav"]
FOLDERS = ["assets", "eval_heldout", "qa_checks"]


def cell(kind, source):
    base = {"cell_type": kind, "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}
    return {**base, "outputs": [], "execution_count": None} if kind == "code" else base


NOTEBOOK_CELLS = [
    cell("markdown", """
# cubic.ai: GPU metrics

Runs every measurement that needs a GPU, then zips the results. **Before you start**
1. Notebook settings: *Accelerator* = GPU (T4 x2 or P100), *Internet* = **On**.
2. Add two inputs: the dataset made from `cubic_ai_eval.zip`, and the dataset holding `sovereign-qwen-Q4_K_M.gguf` and `mmproj-f16.gguf`.
3. Choose what to run in the next cell. `FAST = True` does a short end-to-end check (about 25 minutes) before the full run (several hours).

The notebook is resumable: if the session stops, run it again from the top and finished work is skipped. Download `results.zip` at the end
(or before the session ends) and unpack it into the `runs/` folder of the project.
"""),
    cell("code", """
# ---- what to run -------------------------------------------------------------------------------------------------
RUN_QUALITY    = True    # 532 held-out items x 3 models: ANLS / relaxed accuracy / EM / F1, cascade, verifier, calibration
RUN_TEXTQA     = True    # text-native PDFs: abstention, faithfulness, robustness to paraphrase and ASR-style noise
RUN_EFFICIENCY = True    # latency, throughput, memory on this GPU
RUN_EGRESS     = True    # zero-network-egress workload check
FAST           = False   # True = small samples, a quick end-to-end check of the whole notebook
"""),
    cell("code", """
import glob, os, shutil, subprocess, sys, time

def sh(cmd, check=True, env=None):
    print(f"\\n$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    if check and p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    return p.returncode

zips = glob.glob("/kaggle/input/**/cubic_ai_eval.zip", recursive=True)
assert zips, "add the dataset that contains cubic_ai_eval.zip as an input"
if not os.path.exists("/kaggle/working/proj"):
    shutil.unpack_archive(zips[0], "/kaggle/working/proj")
os.chdir("/kaggle/working/proj")
GGUF = (glob.glob("/kaggle/input/**/sovereign-qwen-Q4_K_M.gguf", recursive=True) or [None])[0]
MMPROJ = (glob.glob("/kaggle/input/**/mmproj-f16.gguf", recursive=True) or [None])[0]
assert GGUF and MMPROJ, "add the dataset that contains the two .gguf files as an input"
print("code:", os.getcwd(), "\\ngguf:", GGUF, "\\nmmproj:", MMPROJ)
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
"""),
    cell("code", """
sh("pip install -q langgraph qdrant-client sentence-transformers pymupdf python-docx openpyxl python-pptx beautifulsoup4 faster-whisper psutil pyarrow datasets fastapi httpx python-multipart itsdangerous cryptography")
# first-time model downloads (embedding + speech) while internet is on; later steps run in strict offline mode
os.environ["ALLOW_ONLINE"] = "1"
sh("python -c \\"from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); from faster_whisper import WhisperModel; WhisperModel('base'); print('models cached')\\"")
"""),
    cell("code", """
# ---- Ollama (the same server the application uses) ------------------------------------------------------------------
sh("apt-get update -qq && apt-get install -y -qq zstd", check=False)
sh("curl -fsSL https://ollama.com/install.sh | sh")
store = max(["/kaggle/temp", "/tmp", "/kaggle/working"], key=lambda p: shutil.disk_usage(p).free if os.path.exists(p) else 0)
OLLAMA_ENV = {**os.environ, "OLLAMA_MODELS": os.path.join(store, "ollama_models"), "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_KEEP_ALIVE": "30m", "OLLAMA_MAX_LOADED_MODELS": "3"}
os.environ.update({k: OLLAMA_ENV[k] for k in ("OLLAMA_MODELS", "OLLAMA_NUM_PARALLEL", "OLLAMA_KEEP_ALIVE", "OLLAMA_MAX_LOADED_MODELS")})
server = subprocess.Popen(["ollama", "serve"], env=OLLAMA_ENV, stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
import urllib.request
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=2); break
    except Exception:
        time.sleep(1)
print("ollama server up; models stored in", OLLAMA_ENV["OLLAMA_MODELS"], f"({shutil.disk_usage(store).free / 1e9:.0f} GB free)")
"""),
    cell("code", """
# ---- the three models: base 3B, base 7B (to measure what fine-tuning added), and your fine-tuned reasoner ----------------
for name in ("qwen2.5vl:3b", "qwen2.5vl:7b", "qwen2.5:3b"):
    sh(f"ollama pull {name}")
text = open("Modelfile.sovereign").read().replace("./sovereign-qwen-Q4_K_M.gguf", GGUF).replace("./mmproj-f16.gguf", MMPROJ)
open("Modelfile.kaggle", "w").write(text)
sh("ollama create sovereign-qwen -f Modelfile.kaggle")
sh("ollama list")
"""),
    cell("code", """
# ---- smoke test: one real image question through the application's own code path ------------------------------------------
sh('''python - <<'EOF'
import json, time, agentic_graph as g
rec = json.loads(open("eval_heldout/heldout.jsonl").readline())
for model in ("qwen2.5vl:3b", "qwen2.5vl:7b", "sovereign-qwen:latest"):
    prompt = g.build_prompt(rec["question"], "", "extractive", has_image=True, model=model)
    t = time.time(); raw, conf, secs = g.call_ollama(model, prompt, rec["image"], 48)
    print(f"{model:<24} {secs:5.1f}s  conf={conf}  answer={raw.strip()[:50]!r}   gold={rec['answers'][:2]}")
EOF''')
sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
"""),
    cell("code", """
# ---- 1 + 2: answer quality, cascade, verifier, calibration ------------------------------------------------------------------
if RUN_QUALITY:
    MODELS = "qwen2.5vl:3b qwen2.5vl:7b sovereign-qwen:latest"
    limit = "--limit 120" if FAST else ""
    sh(f"python evaluate.py run --models {MODELS} --data eval_heldout/heldout.jsonl --tag heldout {limit}")
    sh(f"python evaluate.py report --models {MODELS} --small qwen2.5vl:3b --large sovereign-qwen:latest --tag heldout")
    shutil.copy("runs/heldout/report.md", "runs/heldout/report_cascade_3b_to_sovereign.md")
    shutil.copy("runs/heldout/report.json", "runs/heldout/report_cascade_3b_to_sovereign.json")
    # the same cascade built from the UN-fine-tuned 7B: shows what the fine-tune itself contributes to the cascade
    sh(f"python evaluate.py report --models {MODELS} --small qwen2.5vl:3b --large qwen2.5vl:7b --tag heldout")
    shutil.copy("runs/heldout/report.md", "runs/heldout/report_cascade_3b_to_base7b.md")
    shutil.copy("runs/heldout/report.json", "runs/heldout/report_cascade_3b_to_base7b.json")
    sh(f"python evaluate.py report --models {MODELS} --small qwen2.5vl:3b --large sovereign-qwen:latest --tag heldout")   # leave the main report in place
"""),
    cell("code", """
# ---- 3 + 8: faithfulness, abstention, robustness (text-native PDFs, full pipeline) ------------------------------------------
if RUN_TEXTQA:
    n_ans, n_un = (100, 50) if FAST else (200, 100)
    common = f"--answerable {n_ans} --unanswerable {n_un}"
    cpu_like = {**os.environ, "IMAGE_FALLBACK_FOR_TEXT_DOCS": "0"}      # the deployment default: a text document is never re-read as a picture
    sh(f"python eval_textqa.py paraphrase --model qwen2.5:3b {common}", env=cpu_like)
    for tag, reasoner in (("sov", "sovereign-qwen:latest"), ("base7b", "qwen2.5vl:7b"), ("base3b", "qwen2.5vl:3b")):
        sh(f"python eval_textqa.py run --reasoner {reasoner} --tag {tag} {common}", env=cpu_like)
    for pert in ("asr_drop", "asr_typo", "paraphrase"):
        sh(f"python eval_textqa.py run --reasoner sovereign-qwen:latest --tag sov_{pert} --perturb {pert} {common}", env=cpu_like)
    # ablation: what happens when a text document may ALSO be read as an image (the GPU default)
    sh(f"python eval_textqa.py run --reasoner sovereign-qwen:latest --tag sov_imagefallback {common}", env={**os.environ, "IMAGE_FALLBACK_FOR_TEXT_DOCS": "1"})
    sh("python eval_textqa.py report --tags sov base7b base3b sov_asr_drop sov_asr_typo sov_paraphrase sov_imagefallback", env=cpu_like)
    sh("python faithfulness_labels.py export --tag sov --n 100", check=False, env=cpu_like)   # a CSV for the 100 hand labels
"""),
    cell("code", """
# ---- 6: efficiency on this GPU -----------------------------------------------------------------------------------------------
if RUN_EFFICIENCY:
    sh("python bench_efficiency.py --runs 5 --out runs/efficiency_gpu")
"""),
    cell("code", """
# ---- 9: zero egress (offline flags on; the guard refuses and counts any outside connection) ---------------------------------
if RUN_EGRESS:
    strict = {k: v for k, v in os.environ.items() if k != "ALLOW_ONLINE"}
    sh("python egress_check.py", check=False, env=strict)
    sh("python egress_check.py --control", check=False, env=strict)
    sh("python egress_check.py --watch-processes ollama --seconds 20", check=False, env=strict)
"""),
    cell("code", """
# ---- collect everything -------------------------------------------------------------------------------------------------------
sh("python collect_facts.py", check=False)
shutil.make_archive("/kaggle/working/results", "zip", "runs")
print("done: download /kaggle/working/results.zip and unpack it into the project's runs/ folder")
sh("ls -la /kaggle/working/results.zip")
"""),
    cell("markdown", """
## On your laptop afterwards
```
cd E:\\mp_docvqa
# unpack results.zip into the runs folder, then
python make_paper_tables.py
```
`paper_results.md` and `paper_results.tex` are the tables for the paper. Anything not measured is listed as such.
"""),
]


def build():
    os.makedirs(OUT, exist_ok=True)
    notebook = {"cells": NOTEBOOK_CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 4}
    with open(os.path.join(OUT, "kaggle_metrics.ipynb"), "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)

    zip_path = os.path.join(OUT, "cubic_ai_eval.zip")
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE:
            path = os.path.join(ROOT, name)
            if os.path.exists(path):
                z.write(path, name)
                count += 1
            else:
                print("  (not found, skipped):", name)
        for folder in FOLDERS:
            for dirpath, _, files in os.walk(os.path.join(ROOT, folder)):
                for fn in files:
                    full = os.path.join(dirpath, fn)
                    z.write(full, os.path.relpath(full, ROOT))
                    count += 1
    readme = f"""Running the GPU metrics on Kaggle
==================================
1. kaggle.com > Datasets > New dataset: upload cubic_ai_eval.zip ({os.path.getsize(zip_path) / 1e6:.0f} MB). Name it e.g. cubic-ai-eval.
2. If the two model files are not already a dataset: New dataset with sovereign-qwen-Q4_K_M.gguf and mmproj-f16.gguf (from E:\\mp_docvqa).
3. New notebook > File > Import notebook > kaggle_metrics.ipynb.
4. Settings: Accelerator GPU (T4 x2 or P100), Internet ON. Add both datasets as inputs.
5. Run it. First try FAST = True in the second cell (about 25 min) to confirm everything works, then FAST = False.
6. At the end download /kaggle/working/results.zip, unpack it into E:\\mp_docvqa\\runs, and run: python make_paper_tables.py
Kaggle GPU sessions are limited to about 12 h and a weekly quota (about 30 h); the notebook is resumable.
"""
    open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8").write(readme)
    print(f"wrote {OUT}: {count} files in the zip ({os.path.getsize(zip_path) / 1e6:.0f} MB), notebook with {len(NOTEBOOK_CELLS)} cells")


if __name__ == "__main__":
    build()
