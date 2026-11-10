from datasets import load_dataset
import json, random

print("[+] Loading lmms-lab/DocVQA (validation split)...")
ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
print(f"[+] Loaded {len(ds)} real DocVQA examples.")

random.seed(42)
indices = list(range(len(ds)))
random.shuffle(indices)

train_idx = indices[:300]
eval_idx = indices[300:320]

def export(idx_list, filename):
    count = 0
    with open(filename, "w", encoding="utf-8") as f:
        for i in idx_list:
            item = ds[i]
            image_path = f"documents/docvqa_{item['questionId']}.png"
            item["image"].save(image_path)
            record = {
                "id": f"docvqa_{item['questionId']}",
                "image": image_path,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{item['question']}"},
                    {"from": "gpt", "value": item["answers"]}
                ],
                "image_names": [image_path]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print(f"[✓] Wrote {count} REAL DocVQA rows to {filename}")

import os
os.makedirs("documents", exist_ok=True)
export(train_idx, "real_docvqa_train_300.jsonl")
export(eval_idx, "real_docvqa_eval_20.jsonl")
