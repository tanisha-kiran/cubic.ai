"""
Question perturbations for the robustness tests.

  asr_drop   drop a fraction of the words (a recogniser skipping words)
  asr_typo   garble a fraction of the words (a recogniser mis-hearing: character swaps, deletions, doubled letters)
  paraphrase a rewrite produced by a language model (see make_paraphrases in eval_textqa.py)

The noise is deterministic for a given (question, mode, rate, seed), so every system sees the identical corrupted
question and results are repeatable. Question words that carry no content are never the only thing removed: at
least half of the words always survive, and the first word (usually the question word) is kept, because a real
recogniser rarely loses it.
"""
import random

PARAPHRASE_PROMPT = (
    "Rewrite the question below in different words while keeping exactly the same meaning and the same answer. "
    "Do not answer it. Reply with the rewritten question only.\n\nQuestion: {question}\nRewritten question:"
)


def _rng(text: str, mode: str, rate: float, seed: int) -> random.Random:
    return random.Random(f"{seed}|{mode}|{rate}|{text}")


def drop_words(question: str, rate: float = 0.15, seed: int = 0) -> str:
    words = question.split()
    if len(words) < 4:
        return question
    rng = _rng(question, "drop", rate, seed)
    keep = [words[0]] + [w for w in words[1:] if rng.random() >= rate]
    if len(keep) < max(2, len(words) // 2):
        keep = words[: max(2, len(words) // 2)]
    return " ".join(keep)


def garble_word(word: str, rng: random.Random) -> str:
    letters = [i for i, c in enumerate(word) if c.isalpha()]
    if len(letters) < 3:
        return word
    kind = rng.choice(["swap", "delete", "double"])
    i = rng.choice(letters[:-1]) if kind == "swap" else rng.choice(letters)
    if kind == "swap" and word[i + 1].isalpha():
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "delete":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def typo_words(question: str, rate: float = 0.15, seed: int = 0) -> str:
    rng = _rng(question, "typo", rate, seed)
    words = question.split()
    return " ".join(garble_word(w, rng) if (i > 0 and rng.random() < rate) else w for i, w in enumerate(words))


def perturb(question: str, mode: str, rate: float = 0.15, seed: int = 0) -> str:
    if mode in (None, "", "none"):
        return question
    if mode == "asr_drop":
        return drop_words(question, rate, seed)
    if mode == "asr_typo":
        return typo_words(question, rate, seed)
    raise ValueError(f"unknown perturbation {mode!r}")


if __name__ == "__main__":
    q = "In what country is Normandy located and who ruled it?"
    assert perturb(q, "none") == q
    assert perturb(q, "asr_drop", 0.3) == perturb(q, "asr_drop", 0.3)             # deterministic
    assert perturb(q, "asr_drop", 0.3) != q and len(perturb(q, "asr_drop", 0.3).split()) >= 5
    assert perturb(q, "asr_typo", 0.5) != q and perturb(q, "asr_typo", 0.5).split()[0] == "In"
    assert perturb("Who?", "asr_drop") == "Who?"                                    # too short to corrupt
    print("drop :", perturb(q, "asr_drop", 0.3))
    print("typo :", perturb(q, "asr_typo", 0.4))
    print("robustness self-test passed")
