import json
import os
import random
import urllib.request

def download_file(url, local_filename):
    print(f"[+] Downloading {url} -> {local_filename}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    req = urllib.request.Request(url, headers=headers)
    
    with urllib.request.urlopen(req) as response:
        with open(local_filename, 'wb') as out_file:
            out_file.write(response.read())
    
    file_size_mb = os.path.getsize(local_filename) / (1024 * 1024)
    print(f"[✓] Download completed. Local file size: {file_size_mb:.2f} MB")

def process_and_slice_mp_docvqa(train_size=300, eval_size=20):
    # Hardcoded deep URLs pointing explicitly to the raw dataset files
    urls = {
        "val": "https://huggingface.co",
        "train": "https://huggingface.co"
    }

    for split, url in urls.items():
        local_json = f"{split}.json"
        
        # If the file is a leftover HTML file (around 175KB) or missing, delete it and download real data
        if os.path.exists(local_json):
            size_kb = os.path.getsize(local_json) / 1024
            if size_kb < 1000: # Any real split file here will be much larger than 1MB
                print(f"[-] Removing invalid/broken placeholder file: {local_json} ({size_kb:.2f} KB)")
                os.remove(local_json)
                
        if not os.path.exists(local_json):
            download_file(url, local_json)

    print("\n[+] Slicing dataset into VLM training splits...")
    with open("train.json", "r", encoding="utf-8") as f:
        raw_payload = json.load(f)

    all_elements = raw_payload.get("data", [])
    print(f"[+] Total elements in source: {len(all_elements)}")

    random.seed(42)
    random.shuffle(all_elements)

    selected_train = all_elements[:train_size]
    selected_eval = all_elements[train_size : train_size + eval_size]

    def export_to_jsonl(subset, output_filename):
        count = 0
        with open(output_filename, 'w', encoding='utf-8') as out_f:
            for item in subset:
                record = {
                    "id": f"mp_docvqa_{item.get('questionId')}",
                    "doc_id": item.get('docId'),
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"<image>\n{item.get('question')}\nAnswer based on multi-page spatial context."
                        },
                        {
                            "from": "gpt",
                            "value": item.get("answers", [""]) if item.get("answers") else ""
                        }
                    ],
                    "image_names": item.get("images", [])
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                count += 1
        print(f"[✓] Created {output_filename} with {count} structured items.")

    export_to_jsonl(selected_train, "sovereign_mp_train_300.jsonl")
    export_to_jsonl(selected_eval, "sovereign_mp_demo_20.jsonl")

if __name__ == "__main__":
    process_and_slice_mp_docvqa()
