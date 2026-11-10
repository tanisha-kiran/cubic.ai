import json
import random
def generate_offline_mp_docvqa_workspace(train_count=300, demo_count=20):
    print("[+] Initializing offline sovereign data generator for MP-DocVQA...")
    sample_questions = [
        ("What is the total compound balance listed in Section {}?", ["$15,000", "15000.00"]),
        ("Which entity signed the document on page {}?", ["John Doe", "Authorized Agent"]),
        ("What is the serial identification number on the figure?", ["SN-90210", "90210"]),
        ("What baseline effective date is established in paragraph {}?", ["January 12, 1994", "12/01/1994"]),
        ("What is the net operating percentage change?", ["14.5%", "0.145"])
    ]
    def construct_dataset_array(size_target):
        dataset_records = []
        random.seed(42)
        for index in range(size_target):
            q_text, answers = random.choice(sample_questions)
            document_id = f"doc_hash_{random.randint(10000, 99999)}"
            page_count = random.randint(2, 5)
            simulated_images = [f"documents/{document_id}_page_{p}.png" for p in range(1, page_count + 1)]
            record = {
                "id": f"mp_docvqa_sim_{1000 + index}",
                "doc_id": document_id,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{q_text.format(random.randint(1, page_count))}\nAnswer precisely based on multi-page structural context."},
                    {"from": "gpt", "value": answers}
                ],
                "image_names": simulated_images
            }
            dataset_records.append(record)
        return dataset_records
    train_subset = construct_dataset_array(train_count)
    demo_subset = construct_dataset_array(demo_count)
    def write_jsonl_output(records_list, filename):
        with open(filename, "w", encoding="utf-8") as f:
            for item in records_list:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[✓] Created {filename} with {len(records_list)} isolated rows.")
    write_jsonl_output(train_subset, "sovereign_mp_train_300.jsonl")
    write_jsonl_output(demo_subset, "sovereign_mp_demo_20.jsonl")
if __name__ == "__main__":
    generate_offline_mp_docvqa_workspace()
