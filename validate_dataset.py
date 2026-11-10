import json
import os

def validate_jsonl_file(filename):
    print(f"[+] Commencing Stage A verification on: {filename}")
    if not os.path.exists(filename):
        print(f"[-] Validation Failed: {filename} does not exist.")
        return False
        
    error_count = 0
    line_count = 0
    
    with open(filename, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line_count += 1
            try:
                record = json.loads(line)
                
                # Check for mandatory fine-tuning keys
                if "id" not in record or "conversations" not in record or "image_names" not in record:
                    print(f"[-] Line {idx+1}: Missing structural keys (id, conversations, or image_names).")
                    error_count += 1
                    continue
                    
                # Validate conversational list model
                convs = record["conversations"]
                if not isinstance(convs, list) or len(convs) != 2:
                    print(f"[-] Line {idx+1}: 'conversations' must be a list containing exactly 2 items.")
                    error_count += 1
                    continue
                    
                # Validate multi-page imagery tracking strings
                imgs = record["image_names"]
                if not isinstance(imgs, list) or len(imgs) == 0:
                    print(f"[-] Line {idx+1}: 'image_names' must be a non-empty list of page paths.")
                    error_count += 1
                    continue
                    
                # Enforce visual grounding instruction patterns
                human_turn = convs[0].get("value", "")
                if "<image>" not in human_turn:
                    print(f"[-] Line {idx+1}: Human query is missing mandatory spatial token "<image>".")
                    error_count += 1
                    
                # Verify exact type matches for targets
                gpt_turn = convs[1].get("value", "")
                if not gpt_turn:
                    print(f"[-] Line {idx+1}: Ground truth target text value is empty.")
                    error_count += 1
                    
            except json.JSONDecodeError as je:
                print(f"[-] Line {idx+1}: Corrupt JSON sequence - {je}")
                error_count += 1
                
    if error_count == 0:
        print(f"[✓] PASS: {filename} verified cleanly. Total validated lines: {line_count}\n")
        return True
    else:
        print(f"[-] FAIL: Found {error_count} structural errors in {filename}.\n")
        return False

if __name__ == "__main__":
    v1 = validate_jsonl_file("sovereign_mp_train_300.jsonl")
    v2 = validate_jsonl_file("sovereign_mp_demo_20.jsonl")
    if v1 and v2:
        print("[✓] STAGE A COMPLIANCE: Data schemas completely safe for offline testing.")
