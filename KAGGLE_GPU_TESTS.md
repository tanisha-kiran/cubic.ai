# Tests that need a GPU (run on Kaggle)

Setup is the same as `kaggle_upload/README.txt`: GPU on, internet on, the eval dataset and the two model files added.
Every `evaluate.py run` is resumable: if the session stops, run the same cell again.
ANLS, relaxed accuracy, EM and F1 are all computed by `evaluate.py report` (it writes them to `runs/<tag>/report.md`).

## Before anything else: the 3B model broke in the first run

In `results.zip`, `heldout/qwen2.5vl_3b.jsonl` has **387 of 532 answers equal to `??????????`**. The 3B model started
producing question marks part-way through, so its scores (ANLS about 0.245) and the whole cascade are invalid.
The 7B and the fine-tuned model look normal. So that the problem shows up early next time, run this after the 3B run
and stop if the number is not close to 0:

```python
import json
rows = [json.loads(l) for l in open("runs/heldout_casc/qwen2.5vl_3b.jsonl")]
print(sum(r["raw"].strip().startswith("??") for r in rows), "of", len(rows), "answers are question marks")
```

If it happens again, restart the Ollama server between models (`pkill ollama; ollama serve &`) and try
`OLLAMA_FLASH_ATTENTION=0` before starting it. I could not confirm the cause from the logs.

## T1  Equal-resolution comparison (ANLS / relaxed accuracy)

The fine-tuned model was trained at 512x512 (262,144 px) and ran at that size; the base 7B ran at 1,638,400 px.
Run both at the same budget, once at each size:

```bash
# same budget = the size the fine-tuned model was trained at
python evaluate.py run    --models qwen2.5vl:7b sovereign-qwen:latest --data eval_heldout/heldout.jsonl --tag eqres_262k --max-pixels 262144
python evaluate.py report --models qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:7b --large sovereign-qwen:latest --tag eqres_262k

# same budget = the size the base model used
python evaluate.py run    --models qwen2.5vl:7b sovereign-qwen:latest --data eval_heldout/heldout.jsonl --tag eqres_1600k --max-pixels 1638400
python evaluate.py report --models qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:7b --large sovereign-qwen:latest --tag eqres_1600k
```

(The cascade section of those reports is meaningless here; use the first table.)

## T2  Cascade, repeated

```bash
python evaluate.py run    --models qwen2.5vl:3b sovereign-qwen:latest --data eval_heldout/heldout.jsonl --tag heldout_casc
# run the question-mark check above; only continue if it is about 0
python evaluate.py report --models qwen2.5vl:3b sovereign-qwen:latest --small qwen2.5vl:3b --large sovereign-qwen:latest --tag heldout_casc
```

The earlier verifier threshold of 1.0 was chosen from broken 3B data. The new report picks it again on the
calibration fold; read "Escalation rate" and "Accepted-answer precision" in section 2 of the new report.

## T8  Table-only and diagram-only subsets

No labelled subset exists yet. Make one first (about 50 to 100 DocVQA questions whose answer is in a table, and
ChartQA / InfographicVQA questions that read a diagram), save it in the same JSONL format as
`eval_heldout/heldout.jsonl` as `eval_heldout/tables.jsonl`, then:

```bash
python evaluate.py run    --models qwen2.5vl:7b sovereign-qwen:latest --data eval_heldout/tables.jsonl --tag tables
python evaluate.py report --models qwen2.5vl:7b sovereign-qwen:latest --small qwen2.5vl:7b --large sovereign-qwen:latest --tag tables
```

## T14  Reference (centralised-style) comparison

Run a larger reference model on the same 532 questions. The 7B base run in `results.zip` already exists. For a
stronger reference, add a bigger vision-language model to the same command (for example `qwen2.5vl:32b`, if it fits)
and compare the macro means in the report.

```bash
python evaluate.py run    --models qwen2.5vl:32b --data eval_heldout/heldout.jsonl --tag reference
```

## T3  Retraining with the label-masking fix, 3 seeds

Use `training/fixed_dataset_cell.py` in the training notebook, set `SEED` to 1, 2 and 3, one epoch each
(about 2 hours per run at 47 s per step on the logged hardware). Save the loss curve of every run.

## T4  Ablations (needs a code change first)

`agentic_graph.py` has no switch to turn the verifier, the retry or the router off, so this cannot be run yet.
Say if you want those switches added; then each setting is one `eval_textqa.py run --tag <name>` call.
