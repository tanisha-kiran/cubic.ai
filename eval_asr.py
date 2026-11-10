"""
Speech recognition accuracy and speed of the app's on-device Whisper (the voice recorder and audio uploads).

Reference set: LibriSpeech test-clean, a random sample of utterances (the standard public ASR benchmark).
Each utterance is transcribed with the app's own speech.transcribe_bytes (same model, int8 CPU, beam 1, VAD),
so the numbers describe the deployed system, not a lab configuration.

    python eval_asr.py                        # 150 utterances; Whisper base (the app) and tiny
    python eval_asr.py --n 300 --sizes base,small
Needs internet only the first time (dataset sample download); set ALLOW_ONLINE=1 for that run.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(ROOT, "eval_work", "hf_datasets"))
import offline  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import metrics as M  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def load_sample(n: int, seed: int):
    """n LibriSpeech test-clean utterances as (flac_bytes, reference_text, audio_seconds)."""
    cache = os.path.join(ROOT, "eval_work", f"librispeech_{n}_{seed}.json")
    blob_dir = os.path.join(ROOT, "eval_work", f"librispeech_{n}_{seed}")
    if os.path.exists(cache):
        meta = json.load(open(cache, encoding="utf-8"))
        return [(open(os.path.join(blob_dir, m["file"]), "rb").read(), m["text"], m["seconds"]) for m in meta]
    import io
    import random

    import av
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    # one 350 MB file holds all of test-clean; download it once, sample from it locally (streaming proved unreliable)
    path = hf_hub_download("openslr/librispeech_asr", "clean/test/0000.parquet", repo_type="dataset",
                           local_dir=os.path.join(ROOT, "eval_work", "librispeech_raw"))
    table = pq.read_table(path, columns=["audio", "text"])
    picks = random.Random(seed).sample(range(table.num_rows), min(n, table.num_rows))
    audio_col, text_col = table.column("audio"), table.column("text")
    os.makedirs(blob_dir, exist_ok=True)
    out, meta = [], []
    for i, row in enumerate(picks):
        raw = audio_col[row].as_py()["bytes"]
        with av.open(io.BytesIO(raw)) as c:
            seconds = float(c.duration / av.time_base)       # duration from the file itself (PyAV ships with faster-whisper)
        name = f"{i:04d}.flac"
        open(os.path.join(blob_dir, name), "wb").write(raw)
        meta.append({"file": name, "text": text_col[row].as_py(), "seconds": seconds})
        out.append((raw, text_col[row].as_py(), seconds))
    json.dump(meta, open(cache, "w", encoding="utf-8"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sizes", default="base,tiny")
    ap.add_argument("--out", default=os.path.join("runs", "asr"))
    args = ap.parse_args()

    sample = load_sample(args.n, args.seed)
    total_audio = sum(s for _, _, s in sample)
    print(f"[data] {len(sample)} LibriSpeech test-clean utterances, {total_audio / 60:.1f} minutes of audio")
    import speech
    from hardware_profile import PROFILE

    report = {"data": {"set": "LibriSpeech test-clean (random sample)", "utterances": len(sample), "audio_minutes": round(total_audio / 60, 2), "seed": args.seed},
              "setup": {"cpu_threads": PROFILE["num_thread"], "compute_type": "int8", "beam_size": 1, "vad_filter": True, "platform": platform.platform()}, "models": {}}
    for size in args.sizes.split(","):
        speech.MODEL_SIZE, speech._model = size, None
        t = time.perf_counter()
        speech._get_model()
        load_s = time.perf_counter() - t
        pairs, seconds = [], []
        t_all = time.perf_counter()
        for raw, ref, dur in sample:
            t = time.perf_counter()
            text, lang, _ = speech.transcribe_bytes(raw, ".flac", language="en")
            seconds.append(time.perf_counter() - t)
            pairs.append((ref, text))
        wall = time.perf_counter() - t_all
        wer = M.corpus_wer(pairs)
        per = [M.corpus_wer([p])["wer"] for p in pairs]
        lo, hi = M.bootstrap_ci(per, iterations=2000)
        rtf = wall / total_audio
        ordered = sorted(seconds)
        report["models"][size] = {"wer": wer["wer"], "wer_ci95_per_utterance_mean": [lo, hi], "substitutions": wer["substitutions"], "deletions": wer["deletions"],
                                  "insertions": wer["insertions"], "reference_words": wer["reference_words"], "model_load_seconds": round(load_s, 2),
                                  "real_time_factor": round(rtf, 3), "latency_p50_s": round(ordered[len(ordered) // 2], 2),
                                  "latency_p95_s": round(ordered[int(0.95 * (len(ordered) - 1))], 2), "wall_seconds": round(wall, 1)}
        print(f"[whisper-{size:<5}] WER {wer['wer'] * 100:5.2f}%  (S {wer['substitutions']} D {wer['deletions']} I {wer['insertions']} of {wer['reference_words']} words) "
              f"| RTF {rtf:.3f} (1 s of speech takes {rtf:.2f} s) | per-utterance p50 {ordered[len(ordered) // 2]:.2f}s p95 {ordered[int(0.95 * (len(ordered) - 1))]:.2f}s")
        report["models"][size]["examples"] = [{"ref": r, "hyp": h} for r, h in pairs[:5]]
        os.makedirs(args.out, exist_ok=True)       # saved after every model, so a later failure cannot lose finished work
        json.dump(report, open(os.path.join(args.out, "results.json"), "w", encoding="utf-8"), indent=2)
    print(f"written: {args.out}/results.json")


if __name__ == "__main__":
    main()
