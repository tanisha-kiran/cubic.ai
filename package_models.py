"""
Move the AI models between machines with no internet.

    python package_models.py list                          # what would be packaged, with sizes
    python package_models.py export --out offline_bundle/models
    python package_models.py import --src offline_bundle/models

Packaged:
  * Ollama models (default: sovereign-qwen, qwen2.5vl:3b): the manifest plus exactly the files it
    lists. Ollama stores each file under its own SHA-256, so a copy can be verified end to end.
  * Hugging Face cache entries the app loads offline: the sentence embedding model and the Whisper
    speech model.
Import puts them where Ollama and Hugging Face look for them (~/.ollama/models and
~/.cache/huggingface/hub, or OLLAMA_MODELS / HF_HOME if you set those).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

DEFAULT_OLLAMA_MODELS = ["sovereign-qwen:latest", "qwen2.5vl:3b"]
HF_ENTRIES = ["models--sentence-transformers--all-MiniLM-L6-v2", "models--Systran--faster-whisper-base"]


def ollama_dir(models=None):
    """
    Where Ollama keeps its models. A leftover OLLAMA_MODELS variable can point at an empty folder
    while the models live in ~/.ollama/models (it happened on the development machine), so when
    asked about specific models, use whichever candidate actually contains them.
    """
    candidates = [c for c in (os.environ.get("OLLAMA_MODELS"), os.path.join(os.path.expanduser("~"), ".ollama", "models")) if c]
    if models:
        for c in candidates:
            if all(os.path.exists(manifest_path(c, m)) for m in models):
                return c
    return candidates[0]


def hf_dir():
    base = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(base, "hub")


def manifest_path(root, model):
    name, _, tag = model.partition(":")
    return os.path.join(root, "manifests", "registry.ollama.ai", "library", name, tag or "latest")


def blobs_of(root, model):
    """Digests (file names) a model needs, from its manifest."""
    with open(manifest_path(root, model), encoding="utf-8") as f:
        manifest = json.load(f)
    digests = [manifest["config"]["digest"]] + [layer["digest"] for layer in manifest["layers"]]
    return [d.replace(":", "-") for d in digests]


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def copy_file(src, dst, label=""):
    """Copy with a progress line; skip if the destination already has the same size."""
    size = os.path.getsize(src)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        print(f"  skip (already there) {label or os.path.basename(src)}")
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    done, started = 0, time.time()
    tmp = dst + ".part"
    with open(src, "rb") as r, open(tmp, "wb") as w:
        while chunk := r.read(8 * 1024 * 1024):
            w.write(chunk)
            done += len(chunk)
            if size > 64 * 1024 * 1024:
                print(f"\r  {label or os.path.basename(src)}: {done / size:5.0%} of {human(size)}", end="", flush=True)
    os.replace(tmp, dst)
    if size > 64 * 1024 * 1024:
        print(("" if sys.stdout.isatty() else f"  {label or os.path.basename(src)}") + f"  copied {human(size)} ({human(size / max(time.time() - started, 0.01))}/s)")
    return size


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def plan(models):
    root, total, items = ollama_dir(models), 0, []
    for model in models:
        if not os.path.exists(manifest_path(root, model)):
            sys.exit(f"Model '{model}' is not installed in {root} (run `ollama list` to see what is).")
        for blob in blobs_of(root, model):
            path = os.path.join(root, "blobs", blob)
            if not os.path.exists(path):
                sys.exit(f"Model '{model}' is missing file {blob}; re-pull or re-create it first.")
            items.append((model, blob, os.path.getsize(path)))
            total += items[-1][2]
    return items, total


def cmd_list(args):
    items, total = plan(args.models)
    for model in args.models:
        files = [i for i in items if i[0] == model]
        print(f"{model:<26} {len(files)} files, {human(sum(f[2] for f in files))}")
    for entry in HF_ENTRIES:
        path = os.path.join(hf_dir(), entry)
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) if os.path.isdir(path) else None
        print(f"{entry:<62} {human(size) if size is not None else 'NOT FOUND in ' + hf_dir()}")
    print(f"\nOllama models total: {human(total)} (shared files are counted once when copied)")


def cmd_export(args):
    root, out = ollama_dir(args.models), args.out
    items, total = plan(args.models)
    seen, copied = set(), 0
    print(f"Exporting {len(args.models)} Ollama models ({human(total)}) to {out}")
    for model in args.models:
        dst_manifest = manifest_path(os.path.join(out, "ollama"), model)
        os.makedirs(os.path.dirname(dst_manifest), exist_ok=True)
        shutil.copy2(manifest_path(root, model), dst_manifest)
        for blob in blobs_of(root, model):
            if blob not in seen:
                seen.add(blob)
                copied += copy_file(os.path.join(root, "blobs", blob), os.path.join(out, "ollama", "blobs", blob), blob[:23] + "…")
    for entry in HF_ENTRIES:
        src = os.path.join(hf_dir(), entry)
        if not os.path.isdir(src):
            print(f"  WARNING: {entry} is not in {hf_dir()}; run the app once online to download it.")
            continue
        dst = os.path.join(out, "huggingface", entry)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"  copied {entry}")
    with open(os.path.join(out, "models.json"), "w", encoding="utf-8") as f:
        json.dump({"ollama": args.models, "huggingface": HF_ENTRIES}, f, indent=2)
    print(f"\nDone. Exported {human(copied)} of model files.")


def cmd_import(args):
    src = args.src
    if not os.path.exists(os.path.join(src, "models.json")):
        sys.exit(f"{src} does not look like an exported model folder (no models.json).")
    meta = json.load(open(os.path.join(src, "models.json"), encoding="utf-8"))
    root = ollama_dir()
    print(f"Importing into {root}")
    for model in meta["ollama"]:
        sub = os.path.join(src, "ollama")
        for blob in blobs_of(sub, model):
            path = os.path.join(sub, "blobs", blob)
            if args.verify:
                print(f"  verifying {blob[:23]}… ", end="", flush=True)
                if sha256_of(path) != blob.split("-", 1)[1]:
                    sys.exit("FAILED: file is corrupt, copy the bundle again.")
                print("ok")
            copy_file(path, os.path.join(root, "blobs", blob), blob[:23] + "…")
        os.makedirs(os.path.dirname(manifest_path(root, model)), exist_ok=True)
        shutil.copy2(manifest_path(sub, model), manifest_path(root, model))
        print(f"  installed {model}")
    for entry in meta["huggingface"]:
        s = os.path.join(src, "huggingface", entry)
        if os.path.isdir(s):
            d = os.path.join(hf_dir(), entry)
            shutil.copytree(s, d, dirs_exist_ok=True)
            print(f"  installed {entry}")
    print("\nDone. `ollama list` should now show the models (restart Ollama if it was running).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("list", cmd_list), ("export", cmd_export), ("import", cmd_import)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name != "import":
            p.add_argument("--models", nargs="+", default=DEFAULT_OLLAMA_MODELS)
        if name == "export":
            p.add_argument("--out", default=os.path.join("offline_bundle", "models"))
        if name == "import":
            p.add_argument("--src", default=os.path.join("offline_bundle", "models"))
            p.add_argument("--verify", action="store_true", help="re-hash every model file (slow, thorough)")
    a = ap.parse_args()
    a.fn(a)
