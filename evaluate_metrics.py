import json
import os

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
        
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
        
    return previous_row[-1]

def calculate_anls(ground_truth_list, prediction, threshold=0.5):
    # Normalize strings for standard evaluation baseline
    pred = str(prediction).strip().lower()
    
    best_score = 0.0
    for gt in ground_truth_list:
        gt_norm = str(gt).strip().lower()
        if not gt_norm and not pred:
            score = 1.0
        elif not gt_norm or not pred:
            score = 0.0
        else:
            dist = levenshtein_distance(pred, gt_norm)
            max_len = max(len(pred), len(gt_norm))
            normalized_dist = dist / max_len
            score = 1.0 - normalized_dist
            
        if score > best_score:
            best_score = score
            
    # ANLS Rule: If matching score falls below strict threshold, penalize completely to 0.0
    return best_score if best_score >= threshold else 0.0

def run_evaluation_pipeline(ground_truth_jsonl, predictions_file):
    print(f"[+] Commencing local ANLS computation across: {ground_truth_jsonl}")
    
    if not os.path.exists(predictions_file):
        print(f"[-] Missing prediction mock mapping: {predictions_file}")
        # Create a basic sample mock predictions file for Stage A runtime testing
        mock_data = {}
        with open(ground_truth_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                # Mock a correct answer by pulling the first available string answer token
                mock_data[record["id"]] = record["conversations"][1]["value"][0]
        
        with open(predictions_file, "w", encoding="utf-8") as pf:
            json.dump(mock_data, pf, indent=2)
        print(f"[!] Created mock predictions baseline asset at: {predictions_file}")

    with open(predictions_file, "r", encoding="utf-8") as pf:
        predictions = json.load(pf)

    total_anls = 0.0
    total_records = 0

    with open(ground_truth_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            rec_id = record["id"]
            gt_answers = record["conversations"][1]["value"]
            pred_val = predictions.get(rec_id, "")
            
            score = calculate_anls(gt_answers, pred_val)
            total_anls += score
            total_records += 1

    final_anls = (total_anls / total_records) if total_records > 0 else 0.0
    print(f"\n======================================")
    print(f" STAGE A SUMMARY EVALUATION")
    print(f"======================================")
    print(f"[✓] Processed records: {total_records}")
    print(f"[✓] Average Metric (ANLS): {final_anls:.4f}")
    print(f"======================================\n")

if __name__ == "__main__":
    run_evaluation_pipeline("real_docvqa_eval_20.jsonl", "mock_predictions.json")
