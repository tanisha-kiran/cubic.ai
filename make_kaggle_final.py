"""Writes kaggle_upload/kaggle_final_gpu.ipynb: only the GPU tests that are still open (T1, T2, optionally T8 and T14).
Re-use the setup cells of kaggle_metrics.ipynb.   python make_kaggle_final.py"""
import ast
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
old = json.load(open(os.path.join(ROOT, "kaggle_upload", "kaggle_metrics.ipynb"), encoding="utf-8"))
src = lambda i: "".join(old["cells"][i]["source"])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    ast.parse(text)                                   # every cell must at least be valid Python
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = []
cells.append(md("""
# cubic.ai: final GPU run (only the tests still open)

Everything else has already been measured on the laptop or in the first Kaggle run. This notebook runs only:

| Test | What it answers | Rough time on a T4 |
|---|---|---|
| **T1** equal-resolution comparison | Is the fine-tuned model really as good as the base 7B when both see the same image size? | about 2 h (4 model passes) |
| **T2** cascade, repeated | The first 3B run broke ("????" answers); this gives a valid 3B and cascade result | about 1 h |
| T8 (optional) | table-only subset, needs `eval_heldout/tables.jsonl` | depends |
| T14 (optional) | a larger reference model on the same 532 questions | long; off by default |

**Before you start**
1. Settings: *Accelerator* = GPU (T4 x2 or P100), *Internet* = **On**.
2. Add three inputs: the dataset made from `cubic_ai_eval.zip`, the dataset with the two `.gguf` files, and a **new small dataset made from `code_update.zip`** (48 KB: the current `evaluate.py`, `agentic_graph.py` and `app_backend.py`; the old dataset has an older `evaluate.py` that does not repair the "????" answers).
3. Set the flags in the next cell. `FAST = True` runs 120 items per model first (about 25 minutes in total); then run again with `FAST = False`.

The notebook is resumable: run it again from the top and finished work is skipped. Download `/kaggle/working/results_final.zip` at the end.
"""))
cells.append(code("""
# ---- what to run -------------------------------------------------------------------------------------------------
RUN_T1  = True     # equal-resolution comparison: base 7B vs fine-tuned, at 262,144 px and at 1,638,400 px
RUN_T2  = True     # 3B (checked for broken output) + fine-tuned, then the cascade report
RUN_T8  = False    # needs eval_heldout/tables.jsonl (a labelled table-only subset); skipped if the file is missing
RUN_T14 = False    # a larger reference model on the same 532 questions (T4 x2 only; the model is about 20 GB)
REFERENCE_MODEL = "qwen2.5vl:32b"
FAST    = False    # True = 120 items per model, a quick end-to-end check
"""))

setup = src(2).replace('print("code:", os.getcwd()', '''upd = glob.glob("/kaggle/input/**/code_update.zip", recursive=True)
if upd:
    shutil.unpack_archive(upd[0], "/kaggle/working/proj")
    print("code update applied from", upd[0])
assert "is_degenerate" in open("evaluate.py").read(), "add the dataset that contains code_update.zip: the main dataset has an older evaluate.py"
print("code:", os.getcwd()''', 1)
cells.append(code(setup))
cells.append(code(src(3)))

ollama = src(4).replace('"OLLAMA_KEEP_ALIVE": "30m", "OLLAMA_MAX_LOADED_MODELS": "3"', '"OLLAMA_KEEP_ALIVE": "10m", "OLLAMA_MAX_LOADED_MODELS": "1"')
ollama += '''

def restart_ollama(extra_env=None):
    """Stop the server and start a fresh one (used if a model starts producing garbage)."""
    global server, OLLAMA_ENV
    server.terminate()
    time.sleep(3)
    subprocess.run("pkill -f ollama", shell=True)
    time.sleep(3)
    OLLAMA_ENV = {**OLLAMA_ENV, **(extra_env or {})}
    server = subprocess.Popen(["ollama", "serve"], env=OLLAMA_ENV, stdout=open("/kaggle/working/ollama.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            urllib.request.urlopen("http://localhost:11434/api/version", timeout=2); break
        except Exception:
            time.sleep(1)
    print("ollama restarted", extra_env or "")
'''
cells.append(md("One model at a time is kept in GPU memory (`OLLAMA_MAX_LOADED_MODELS=1`). In the first run three models were allowed to stay loaded together, which is one possible cause of the 3B model's broken output; this is a guess, not something the logs prove."))
cells.append(code(ollama))
cells.append(code('''
# ---- the models needed here: base 3B (T2), base 7B (T1), and your fine-tuned reasoner -------------------------------------
for name in ("qwen2.5vl:3b", "qwen2.5vl:7b"):
    sh(f"ollama pull {name}")
text = open("Modelfile.sovereign").read().replace("./sovereign-qwen-Q4_K_M.gguf", GGUF).replace("./mmproj-f16.gguf", MMPROJ)
open("Modelfile.kaggle", "w").write(text)
sh("ollama create sovereign-qwen -f Modelfile.kaggle")
sh("ollama list")
'''))
cells.append(code(src(6)))

cells.append(code('''
import json

def ensure_server():
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=3)
    except Exception:
        print("Ollama is not answering: restarting it")
        restart_ollama()

def run_model(tag, model, data="eval_heldout/heldout.jsonl", extra=""):
    limit = "--limit 120" if FAST else ""
    for attempt in range(4):                       # a dead server stops the run; restart and resume (finished items are kept)
        ensure_server()
        rc = sh(f"python evaluate.py run --models {model} --data {data} --tag {tag} {extra} {limit}", check=False)
        if rc == 0:
            return
        print(f"evaluate.py stopped (attempt {attempt + 1} of 4); restarting Ollama and resuming")
        restart_ollama()
    raise RuntimeError("the model server keeps stopping; stop here and send me the end of ollama.log")

def head(path, n=14):
    print("".join(open(path).readlines()[:n]))

def broken_share(tag, model):
    """Share of logged answers that are garbage such as '????' (same rule as evaluate.is_degenerate)."""
    p = f"runs/{tag}/{model.replace(':', '_').replace('/', '_')}.jsonl"
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    bad = sum(1 for r in rows if len((r.get("raw") or "").strip()) >= 8 and len(set((r.get("raw") or "").strip())) <= 2)
    return bad, len(rows)
'''))

cells.append(md("## T1: equal-resolution comparison\nThe fine-tuned model was trained at 512 x 512 (262,144 px). Both models now see the same pixel budget, once at each size. Read the first table of each report: ChartQA relaxed accuracy, DocVQA and InfographicVQA ANLS."))
cells.append(code('''
if RUN_T1:
    for tag, px in (("eqres_262k", 262144), ("eqres_1600k", 1638400)):
        for m in ("qwen2.5vl:7b", "sovereign-qwen:latest"):
            run_model(tag, m, extra=f"--max-pixels {px}")
        sh(f"python evaluate.py report --models qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:7b --large sovereign-qwen:latest --tag {tag}")
        print(f"\\n===== {tag}: {px:,} pixels for both models =====")
        head(f"runs/{tag}/report.md", 12)
'''))

cells.append(md("## T2: cascade, repeated\nThe 3B model is run first and checked. If more than 2 % of its answers are garbage, the server is restarted with flash attention off and the broken records are regenerated (`evaluate.py` removes them itself on a resumed run). If it is still broken the notebook stops instead of producing misleading cascade numbers."))
cells.append(code('''
if RUN_T2:
    run_model("heldout_casc", "qwen2.5vl:3b")
    bad, n = broken_share("heldout_casc", "qwen2.5vl:3b")
    print(f"3B: {bad} of {n} answers are garbage")
    if bad > 0.02 * max(n, 1):
        print("3B produced garbage again: restarting Ollama with flash attention off and regenerating those answers")
        restart_ollama({"OLLAMA_FLASH_ATTENTION": "0"})
        run_model("heldout_casc", "qwen2.5vl:3b")
        bad, n = broken_share("heldout_casc", "qwen2.5vl:3b")
        print(f"3B after the retry: {bad} of {n} answers are garbage")
        assert bad <= 0.02 * max(n, 1), "the 3B model is still broken: do not use the cascade numbers (try a different GPU type)"
    run_model("heldout_casc", "sovereign-qwen:latest")
    sh("python evaluate.py report --models qwen2.5vl:3b sovereign-qwen:latest --small qwen2.5vl:3b --large sovereign-qwen:latest --tag heldout_casc")
    head("runs/heldout_casc/report.md", 40)
'''))

cells.append(md("## T8 (optional): table-only subset"))
cells.append(code('''
if RUN_T8:
    if os.path.exists("eval_heldout/tables.jsonl"):
        for m in ("qwen2.5vl:7b", "sovereign-qwen:latest"):
            run_model("tables", m, data="eval_heldout/tables.jsonl")
        sh("python evaluate.py report --models qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:7b --large sovereign-qwen:latest --tag tables")
        head("runs/tables/report.md", 14)
    else:
        print("skipped: eval_heldout/tables.jsonl is not in the project. Make the labelled subset first (same format as heldout.jsonl).")
'''))

cells.append(md("## T14 (optional): larger reference model on the same questions\nOff by default. A 32B model needs about 20 GB, so it only fits on T4 x2; on one GPU it would spill into system memory and be extremely slow."))
cells.append(code('''
if RUN_T14:
    sh(f"ollama pull {REFERENCE_MODEL}")
    run_model("reference", REFERENCE_MODEL)
    sh(f"python evaluate.py report --models {REFERENCE_MODEL} --small {REFERENCE_MODEL} --large {REFERENCE_MODEL} --tag reference")
    head("runs/reference/report.md", 14)
'''))

cells.append(code('''
# ---- collect only what this notebook produced ----------------------------------------------------------------------------
final = "/kaggle/working/final"
shutil.rmtree(final, ignore_errors=True)
os.makedirs(final)
for t in ("eqres_262k", "eqres_1600k", "heldout_casc", "tables", "reference"):
    if os.path.isdir(f"runs/{t}"):
        shutil.copytree(f"runs/{t}", f"{final}/{t}")
shutil.copy("/kaggle/working/ollama.log", f"{final}/ollama.log")
shutil.make_archive("/kaggle/working/results_final", "zip", final)
print("done: download /kaggle/working/results_final.zip")
sh("ls -la /kaggle/working/results_final.zip")
'''))
cells.append(md("""
## On your laptop afterwards
Unpack `results_final.zip` into the project's `runs/` folder. The numbers to copy into the report are in
`runs/eqres_262k/report.md`, `runs/eqres_1600k/report.md` and `runs/heldout_casc/report.md`
(Table 1 in each: ChartQA relaxed accuracy, DocVQA ANLS, InfographicVQA ANLS, macro mean). Send them to me and I will fill
tests T1 and T2 in the report.
"""))

import sys
OUTNAME = "kaggle_final_gpu.ipynb"
if "--repeat" in sys.argv:        # the two runs that failed: T1 at 1,638,400 px and the T2 cascade only
    OUTNAME = "kaggle_repeat_gpu.ipynb"
    intro = """
# cubic.ai: repeat of the two GPU runs that failed

The first full run produced valid results for the 262,144-pixel comparison and for the 32B reference model. Two runs failed because the model server stopped
answering part-way, so their logs hold errors. This notebook repeats only those two:

| Run | What it answers | Rough time on a T4 |
|---|---|---|
| **T1 at 1,638,400 px** | Base 7B against the fine-tuned model when both see the larger image size | about 1.5 h (2 model passes) |
| **T2 cascade** | 3B first, then the fine-tuned model when the verifier rejects | about 1 h (2 model passes) |

**Before you start**
1. Settings: *Accelerator* = GPU (T4 x2 or P100), *Internet* = **On**.
2. Add three inputs: the dataset made from `cubic_ai_eval.zip`, the dataset with the two `.gguf` files, and a dataset made from the **new** `code_update.zip` (52 KB). Delete the old `code_update` dataset or add a new version: the new file makes the run restart a stopped server by itself and regenerate failed records.
3. Leave `FAST = False`. Use *Save Version, Save & Run All (Commit)* so the run keeps going if you close the browser.

If the server stops, the notebook restarts it and resumes (up to 4 times) and stops with a clear message if it keeps failing. Download `/kaggle/working/results_repeat.zip` at the end.
"""
    cells[0] = md(intro)
    for c in cells:
        text = "".join(c["source"])
        text = text.replace('for tag, px in (("eqres_262k", 262144), ("eqres_1600k", 1638400)):', 'for tag, px in (("eqres_1600k", 1638400),):   # the 262,144 px run is already done')
        text = text.replace("RUN_T1  = True     # equal-resolution comparison: base 7B vs fine-tuned, at 262,144 px and at 1,638,400 px", "RUN_T1  = True     # equal-resolution comparison at 1,638,400 px (the 262,144 px run is already done)")
        text = text.replace('for t in ("eqres_262k", "eqres_1600k", "heldout_casc", "tables", "reference"):', 'for t in ("eqres_1600k", "heldout_casc"):')
        text = text.replace("results_final", "results_repeat")
        text = text.replace("`runs/eqres_262k/report.md`, `runs/eqres_1600k/report.md` and `runs/heldout_casc/report.md`", "`runs/eqres_1600k/report.md` and `runs/heldout_casc/report.md`")
        c["source"] = text.splitlines(keepends=True)
nb = {"cells": cells, "metadata": old["metadata"], "nbformat": 4, "nbformat_minor": 4}
out = os.path.join(ROOT, "kaggle_upload", OUTNAME)
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out, f"({len(cells)} cells)")
