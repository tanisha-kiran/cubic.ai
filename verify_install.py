"""
Is this machine ready to run cubic.ai with no internet?   python verify_install.py

Checks the Python version, every required package, the local AI models (embedding, speech, and the
Ollama language models, read from disk so the model server need not be running), free disk space
and the login database. Prints one line per check and exits non-zero if something is missing.
"""
import importlib
import json
import os
import shutil
import sys

import offline  # noqa: F401  (offline mode: models must come from the local cache)

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<38} {detail}")


check("Python 3.10+", sys.version_info >= (3, 10), sys.version.split()[0])

required = {"fastapi": "fastapi", "uvicorn": "uvicorn", "starlette": "starlette", "multipart": "python-multipart",
            "itsdangerous": "itsdangerous", "cryptography": "cryptography", "langgraph": "langgraph", "requests": "requests",
            "qdrant_client": "qdrant-client", "sentence_transformers": "sentence-transformers", "torch": "torch",
            "faster_whisper": "faster-whisper", "fitz": "pymupdf", "PIL": "pillow", "docx": "python-docx",
            "openpyxl": "openpyxl", "pptx": "python-pptx", "bs4": "beautifulsoup4"}
missing = []
for module, package in required.items():
    try:
        importlib.import_module(module)
    except Exception as error:
        missing.append(f"{package} ({type(error).__name__})")
check("Python packages", not missing, "all present" if not missing else "missing: " + ", ".join(missing))

try:
    from sentence_transformers import SentenceTransformer
    SentenceTransformer("all-MiniLM-L6-v2")
    check("Embedding model (offline)", True, "all-MiniLM-L6-v2 loads from the local cache")
except Exception as error:
    check("Embedding model (offline)", False, f"{type(error).__name__}: copy it with package_models.py import")

try:
    hub = os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    snap = os.path.join(hub, "models--Systran--faster-whisper-base", "snapshots")
    files = [f for d, _, fs in os.walk(snap) for f in fs] if os.path.isdir(snap) else []
    check("Speech model (Whisper base)", any(f == "model.bin" for f in files), "found" if files else "not found")
except Exception as error:
    check("Speech model (Whisper base)", False, str(error))

import package_models as pm  # noqa: E402

for model in ("sovereign-qwen:latest", "qwen2.5vl:3b"):
    root = pm.ollama_dir([model])
    try:
        blobs = pm.blobs_of(root, model)
        absent = [b for b in blobs if not os.path.exists(os.path.join(root, "blobs", b))]
        check(f"Ollama model {model}", not absent, f"{len(blobs)} files in {root}" if not absent else f"{len(absent)} files missing")
    except FileNotFoundError:
        check(f"Ollama model {model}", False, "not installed (package_models.py import, or ollama pull)")

check("Ollama program", shutil.which("ollama") is not None or os.path.exists(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")),
      "found" if shutil.which("ollama") or os.path.exists(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")) else "install OllamaSetup.exe")

free_gb = shutil.disk_usage(".").free / 1e9
check("Free disk space here", free_gb > 3, f"{free_gb:.1f} GB free (documents, indexes and images need room)")

import auth  # noqa: E402

users = auth.list_users()
check("Sign-in accounts", True, f"{len(users)} account(s)" if users else "none yet: the first start creates an admin and shows its password")

print()
print("READY" if all(results) else "NOT READY: fix the FAIL lines above")
sys.exit(0 if all(results) else 1)
