"""
Standard DocVQA-family metrics.

- ANLS (Biten et al., 2019): official DocVQA / InfographicVQA metric, tau=0.5.
- Relaxed accuracy (Masry et al., 2022): official ChartQA metric -- numeric
  answers within 5% of the target count as correct, others need exact match.
- Exact match and token F1 (SQuAD-style normalization), reported for all sets.

Every function takes a prediction string and a list of acceptable answers
and returns the best score over the list.
"""

import random
import re
import string
from collections import Counter


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        current = [i + 1]
        for j, cb in enumerate(b):
            current.append(min(previous[j + 1] + 1, current[j] + 1, previous[j] + (ca != cb)))
        previous = current
    return previous[-1]


def anls(prediction: str, answers: list, tau: float = 0.5) -> float:
    # Official implementation: lowercase + whitespace-collapse, no punctuation stripping.
    pred = " ".join(str(prediction).strip().lower().split())
    best = 0.0
    for gt in answers:
        gt = " ".join(str(gt).strip().lower().split())
        if not gt and not pred:
            return 1.0
        if not gt or not pred:
            continue
        nl = _levenshtein(pred, gt) / max(len(pred), len(gt))
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


def normalize(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: list) -> float:
    pred = normalize(prediction)
    return float(any(pred == normalize(gt) for gt in answers))


def token_f1(prediction: str, answers: list) -> float:
    pred_tokens = normalize(prediction).split()
    best = 0.0
    for gt in answers:
        gt_tokens = normalize(gt).split()
        if not pred_tokens or not gt_tokens:
            best = max(best, float(pred_tokens == gt_tokens))
            continue
        common = sum((Counter(pred_tokens) & Counter(gt_tokens)).values())
        if common == 0:
            continue
        precision, recall = common / len(pred_tokens), common / len(gt_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def _to_float(text: str):
    text = str(text).strip().replace(",", "").replace("$", "")
    is_percent = text.endswith("%")
    try:
        value = float(text.rstrip("%"))
    except ValueError:
        return None
    return value, is_percent


def relaxed_accuracy(prediction: str, answers: list, tolerance: float = 0.05) -> float:
    for gt in answers:
        p, g = _to_float(prediction), _to_float(gt)
        if p is not None and g is not None:
            p_val, g_val = p[0], g[0]
            if g_val == 0:
                if p_val == 0:
                    return 1.0
            elif abs(p_val - g_val) / abs(g_val) <= tolerance:
                return 1.0
        elif str(prediction).strip().lower() == str(gt).strip().lower():
            return 1.0
    return 0.0


def primary_metric(source: str) -> str:
    return "relaxed_acc" if source == "chartqa" else "anls"


def score_all(prediction: str, answers: list) -> dict:
    return {
        "anls": anls(prediction, answers),
        "relaxed_acc": relaxed_accuracy(prediction, answers),
        "em": exact_match(prediction, answers),
        "f1": token_f1(prediction, answers),
    }


def bootstrap_ci(values: list, iterations: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(iterations))
    return means[int(alpha / 2 * iterations)], means[int((1 - alpha / 2) * iterations) - 1]


def paired_bootstrap_pvalue(a: list, b: list, iterations: int = 2000, seed: int = 0) -> float:
    """
    One-sided paired bootstrap test that system A beats system B
    (Koehn, 2004). Returns the fraction of resamples where A <= B.
    """
    rng = random.Random(seed)
    n = len(a)
    if n == 0 or n != len(b):
        return 1.0
    worse = 0
    for _ in range(iterations):
        idx = [rng.randrange(n) for _ in range(n)]
        if sum(a[i] for i in idx) <= sum(b[i] for i in idx):
            worse += 1
    return worse / iterations


# ===================================================================== correctness, selective prediction, calibration
CORRECT_ANLS = 0.5   # an answer counts as "correct" for verifier statistics at ANLS >= 0.5 (the metric's own cut-off)


def correct_flag(source: str, record: dict) -> bool:
    """Binary correctness of one logged answer, using each benchmark's official metric."""
    return record["relaxed_acc"] >= 1.0 if source == "chartqa" else record["anls"] >= CORRECT_ANLS


def risk_coverage(confidences: list, correct: list):
    """
    Risk-coverage curve for selective prediction: answer the k most confident questions, abstain on the rest.
    Returns (coverage, risk) lists where risk = error rate among the answered ones, and AURC = the mean of
    that risk over all coverage levels (Geifman & El-Yaniv, 2017; lower is better).
    """
    n = len(correct)
    order = sorted(range(n), key=lambda i: -confidences[i])      # most confident first
    wrong, coverage, risk = 0, [], []
    for k, i in enumerate(order, 1):
        wrong += 0 if correct[i] else 1
        coverage.append(k / n)
        risk.append(wrong / k)
    return coverage, risk, (sum(risk) / n if n else 0.0)


def aurc_reference(correct: list):
    """(oracle, random): the best possible AURC for these answers (all correct ones first) and the no-skill one."""
    n = len(correct)
    if not n:
        return 0.0, 0.0
    right = sum(1 for c in correct if c)
    oracle = [0.0] * right + [(k - right) / k for k in range(right + 1, n + 1)]
    return sum(oracle) / n, 1 - right / n


def selective_accuracy(confidences: list, correct: list, coverages=(0.5, 0.7, 0.8, 0.9, 1.0)) -> dict:
    """Accuracy of the answers kept when only the top `coverage` fraction (by confidence) is answered."""
    n = len(correct)
    order = sorted(range(n), key=lambda i: -confidences[i])
    out = {}
    for c in coverages:
        keep = max(1, round(c * n)) if n else 0
        out[c] = sum(1 for i in order[:keep] if correct[i]) / keep if keep else 0.0
    return out


def expected_calibration_error(confidences: list, correct: list, bins: int = 10):
    """ECE: weighted gap between stated confidence and actual accuracy. Only meaningful for real token probabilities."""
    n = len(correct)
    if not n:
        return None
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i in range(n) if lo <= confidences[i] < hi or (b == bins - 1 and confidences[i] == 1.0)]
        if idx:
            total += len(idx) / n * abs(sum(confidences[i] for i in idx) / len(idx) - sum(1.0 for i in idx if correct[i]) / len(idx))
    return total


# ===================================================================== speech: word error rate
def asr_words(text: str) -> list:
    """LibriSpeech-style normalisation: lower case, apostrophes kept, all other punctuation removed."""
    kept = "".join(ch if (ch.isalnum() or ch in "' ") else " " for ch in str(text).lower())
    return kept.split()


def word_edits(ref: list, hyp: list):
    """(substitutions, deletions, insertions) of the minimum word-level edit script from ref to hyp."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, sub, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dele += 1; i -= 1
        else:
            ins += 1; j -= 1
    return sub, dele, ins


def corpus_wer(pairs: list) -> dict:
    """pairs = [(reference_text, hypothesis_text)]. Corpus WER = total word edits / total reference words."""
    sub = dele = ins = words = 0
    for ref, hyp in pairs:
        r, h = asr_words(ref), asr_words(hyp)
        s, d, i = word_edits(r, h)
        sub, dele, ins, words = sub + s, dele + d, ins + i, words + len(r)
    return {"wer": (sub + dele + ins) / words if words else 0.0, "substitutions": sub, "deletions": dele,
            "insertions": ins, "reference_words": words, "utterances": len(pairs)}


# ===================================================================== retrieval
def retrieval_report(results: list, ks=(1, 3, 5, 10)) -> dict:
    """
    results = [{"gold": {chunk ids that contain the evidence}, "ranked": [chunk ids, best first]}].
    Recall@k = a gold chunk is in the top k; MRR = mean 1/rank of the first gold chunk; nDCG@k with binary relevance.
    Queries with no gold chunk are skipped (and counted) rather than scored as failures.
    """
    import math
    scored = [r for r in results if r["gold"]]
    out = {"queries": len(scored), "skipped_no_gold": len(results) - len(scored)}
    if not scored:
        return out
    first_ranks = []
    for r in scored:
        rank = next((i + 1 for i, c in enumerate(r["ranked"]) if c in r["gold"]), None)
        first_ranks.append(rank)
    for k in ks:
        out[f"recall@{k}"] = sum(1 for x in first_ranks if x is not None and x <= k) / len(scored)
    out["mrr"] = sum(1 / x for x in first_ranks if x is not None) / len(scored)
    for k in ks:
        total = 0.0
        for r in scored:
            dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(r["ranked"][:k]) if c in r["gold"])
            ideal = sum(1 / math.log2(i + 2) for i in range(min(len(r["gold"]), k)))
            total += dcg / ideal if ideal else 0.0
        out[f"ndcg@{k}"] = total / len(scored)
    out["_first_ranks"] = first_ranks
    return out


if __name__ == "__main__":
    assert anls("1,450.00", ["1,450.00"]) == 1.0
    assert anls("completely wrong", ["PACE"]) == 0.0
    assert relaxed_accuracy("12000", ["12063"]) == 1.0
    assert relaxed_accuracy("10000", ["12063"]) == 0.0
    assert exact_match("The Pace.", ["pace"]) == 1.0
    assert abs(token_f1("food editors", ["the food editors' conference"]) - 0.8) < 0.01
    print("metrics self-test passed")
