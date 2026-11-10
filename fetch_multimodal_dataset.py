from datasets import load_dataset
import json, random, os

os.makedirs("iteration_2_multimodal_4k/documents", exist_ok=True)
random.seed(42)


def to_record(prefix, qid, image, question, answers):
    image_path = f"iteration_2_multimodal_4k/documents/{prefix}_{qid}.png"
    if not os.path.exists(image_path):
        image.save(image_path)
    if isinstance(answers, str):
        answers = [answers]
    return {
        "id": f"{prefix}_{qid}",
        "image": image_path,
        "conversations": [
            {"from": "human", "value": f"<image>\n{question}"},
            {"from": "gpt", "value": answers},
        ],
        "image_names": [image_path],
    }


all_records = []

# --- DocVQA (documents) ---
print("[+] Loading DocVQA...")
docvqa = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
idx = list(range(len(docvqa)))
random.shuffle(idx)
for i in idx[:1600]:
    item = docvqa[i]
    all_records.append(to_record("docvqa", item["questionId"], item["image"], item["question"], item["answers"]))
print(f"[✓] DocVQA: {len(all_records)} records so far")

# --- ChartQA (charts) ---
print("[+] Loading ChartQA...")
chartqa = load_dataset("HuggingFaceM4/ChartQA", split="train")
idx = list(range(len(chartqa)))
random.shuffle(idx)
before = len(all_records)
for i in idx[:1600]:
    item = chartqa[i]
    all_records.append(to_record("chartqa", i, item["image"], item["query"], item["label"]))
print(f"[✓] ChartQA: {len(all_records) - before} records added")

# --- InfographicsVQA (infographics) ---
print("[+] Loading InfographicsVQA...")
try:
    infoqa = load_dataset("lmms-lab/DocVQA", "InfographicVQA", split="validation")
    idx = list(range(len(infoqa)))
    random.shuffle(idx)
    before = len(all_records)
    for i in idx[:800]:
        item = infoqa[i]
        all_records.append(to_record("infoqa", item["questionId"], item["image"], item["question"], item["answers"]))
    print(f"[✓] InfographicsVQA: {len(all_records) - before} records added")
except Exception as e:
    print(f"[-] InfographicsVQA subset not found under this name ({e}); skipping. "
          f"Search 'huggingface infographicvqa dataset' to confirm the exact repo/config name.")

random.shuffle(all_records)

EVAL_SIZE = 20
eval_records = all_records[:EVAL_SIZE]
train_records = all_records[EVAL_SIZE:]

with open("iteration_2_multimodal_4k/multimodal_eval_20.jsonl", "w", encoding="utf-8") as f:
    for r in eval_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open("iteration_2_multimodal_4k/multimodal_train.jsonl", "w", encoding="utf-8") as f:
    for r in train_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"\n[✓] Total combined pool: {len(all_records)}")
print(f"[✓] Train set: {len(train_records)} -> multimodal_train.jsonl")
print(f"[✓] Held-out eval set: {len(eval_records)} -> multimodal_eval_20.jsonl")
