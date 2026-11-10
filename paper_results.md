# Results for the paper

Every number below was produced by a script in this repository from files in `runs/`. Sections marked NOT YET MEASURED have not been run; the command that produces them is given.

## 0. Experimental setup

- **Deployment hardware (CPU laptop):** 11th Gen Intel(R) Core(TM) i3-1125G4 @ 2.00GHz, 4 cores / 8 threads, 23.7 GB RAM, no GPU; Windows-11-10.0.26200-SP0.
- **Model sizes on disk:** qwen2.5vl:3b 3.2 GB, sovereign-qwen:latest 6.04 GB, qwen2.5:3b 1.93 GB.
- **Held-out benchmark:** 532 items, 132 infoqa, 200 chartqa, 200 docvqa; training documents excluded at the document level (DocVQA/InfographicVQA validation splits and ChartQA train were the training pool; ChartQA *test* is used here).

## 1. Answer quality (official metric per benchmark)

> **NOT YET MEASURED: answer quality, cascade, verifier, calibration.** Needs a GPU: run `kaggle_metrics.ipynb`, download `results.zip`, unpack it into `runs/`, then `python evaluate.py report ...` (the notebook prints the exact command).

## 3. Faithfulness, hallucination and abstention (text-native PDFs, full pipeline)

> **NOT YET MEASURED: faithfulness / abstention / robustness.** Needs a GPU: part of `kaggle_metrics.ipynb` (`eval_textqa.py run ...`).

**Hallucination caught rate** (needs about 100 hand-labelled answers): `python faithfulness_labels.py export --tag <tag>`, fill the last column of the CSV, then `python faithfulness_labels.py score --tag <tag>`.

## 8. Robustness to question noise

> **NOT YET MEASURED: paraphrase / ASR-noise robustness.** `eval_textqa.py run --perturb asr_typo|asr_drop|paraphrase` (GPU, in the notebook).

## 4. Retrieval (text-native PDFs)

20 Wikipedia articles from SQuAD v2 rendered as 144 PDF pages and ingested by the product's own pipeline; 1000 answerable questions; gold evidence is the chunk containing the text around the answer (labelled automatically from answer offsets). Embedding model: all-MiniLM-L6-v2. Evaluated on text-native PDFs because scanned/image pages have no text layer to retrieve from.

**Inside one selected document (how the app is used)**

| Chunking | Method | R@1 | R@3 | R@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|
| merged_600 (product) | dense | 0.659 | 0.854 | 0.911 | 0.769 | 0.799 |
| merged_600 (product) | bm25 | 0.816 | 0.919 | 0.944 | 0.874 | 0.888 |
| merged_600 (product) | hybrid | 0.749 | 0.916 | 0.952 | 0.838 | 0.863 |
| raw_blocks | dense | 0.657 | 0.854 | 0.909 | 0.767 | 0.797 |
| raw_blocks | bm25 | 0.813 | 0.919 | 0.944 | 0.873 | 0.887 |
| raw_blocks | hybrid | 0.748 | 0.915 | 0.950 | 0.837 | 0.862 |
| merged_1200 | dense | 0.691 | 0.871 | 0.913 | 0.788 | 0.814 |
| merged_1200 | bm25 | 0.810 | 0.922 | 0.951 | 0.872 | 0.889 |
| merged_1200 | hybrid | 0.750 | 0.919 | 0.950 | 0.841 | 0.864 |

**Across the whole corpus**

| Chunking | Method | R@1 | R@3 | R@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|
| merged_600 (product) | dense | 0.627 | 0.818 | 0.883 | 0.738 | 0.767 |
| merged_600 (product) | bm25 | 0.794 | 0.902 | 0.920 | 0.855 | 0.867 |
| merged_600 (product) | hybrid | 0.735 | 0.903 | 0.944 | 0.826 | 0.851 |
| raw_blocks | dense | 0.624 | 0.818 | 0.881 | 0.735 | 0.765 |
| raw_blocks | bm25 | 0.791 | 0.902 | 0.920 | 0.853 | 0.866 |
| raw_blocks | hybrid | 0.735 | 0.903 | 0.945 | 0.826 | 0.852 |
| merged_1200 | dense | 0.655 | 0.836 | 0.882 | 0.755 | 0.780 |
| merged_1200 | bm25 | 0.789 | 0.904 | 0.931 | 0.853 | 0.869 |
| merged_1200 | hybrid | 0.730 | 0.903 | 0.947 | 0.825 | 0.852 |

## 5. Speech recognition

150 random LibriSpeech test-clean utterances (17.36 min), transcribed by the app's own code path (faster-whisper, int8, 3 CPU threads, beam 1, VAD).

| Whisper size | WER | Sub/Del/Ins | Ref. words | Real-time factor | p50 (s) | p95 (s) |
|---|---|---|---|---|---|---|
| base | 7.92% | 165/25/32 | 2803 | 0.25 | 1.79 | 2.32 |
| tiny | 9.42% | 212/22/30 | 2803 | 0.14 | 0.95 | 1.22 |

> **NOT YET MEASURED: downstream QA accuracy on ASR transcripts.** Needs spoken questions with reference answers (e.g. text-to-speech of SQuAD questions, then ASR, then the pipeline). Not built yet.

## 6. Efficiency and deployment

> **NOT YET MEASURED: latency, throughput, memory.** `python bench_efficiency.py --out runs/efficiency_cpu` on the laptop (about 15-25 minutes of CPU) and in the notebook for the GPU.


## 7. Training

- QLoRA on `Qwen/Qwen2.5-VL-7B-Instruct`: rank 16, alpha 32, learning rate 2e-4, 5 epochs planned, gradient accumulation 4, target modules q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
- **Trainable parameters:** 47,589,376 of 8,339,756,032 (0.5706%).

- **Logged in the saved notebook:** epoch 1: train loss 7.008244, validation loss 6.965213; the run was at step 222/750 after 2:55:08 when saved, so this file records one epoch only.

> **NOT YET MEASURED: loss curves before/after the label-masking fix, and seed variance (at least 3 seeds).** The masking fix is written (`training/fixed_dataset_cell.py`) but has not been trained. At the speed recorded in the notebook (about 47 s per optimizer step) one epoch of 600 examples is about 2 h, so 3 seeds x 2 variants x 1 epoch is about 12 GPU hours. The three earlier runs mentioned in the project notes are not in the files available here.

## 9. Privacy: zero network egress

Whole-product workload (10 steps: model loading, ingesting 8 file types, indexing, search, speech transcription, fact/advice/summary answering, streaming, web API) with a socket guard installed before any import:

| Check | Result |
|---|---|
| External connection attempts (Python level) | 0 |
| External DNS lookups | 0 |
| Local (loopback) connections allowed | 18 |
| External connections in the OS connection table | 0 |
| OS samples taken | 43 |

Negative control (online model checks re-enabled): the guard recorded 0 connection attempts and 99 DNS lookups (huggingface.co), so the guard can detect egress.

Scope: this covers the application and its libraries. The language models run in a separate program (Ollama); its egress is checked with `python egress_check.py --watch-processes ollama llama-server` while questions are asked, and by repeating the whole workload with the network disabled.

> **NOT YET MEASURED: model-server egress while answering.** Run `python egress_check.py --watch-processes ollama llama-server --seconds 180` and ask a few questions in the app meanwhile.

