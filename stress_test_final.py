"""
Stress test for the REAL agentic pipeline (agentic_graph.run_query),
replacing the earlier stress_test_backend.py which targeted the old
mock-matching FastAPI backend. This tests the graph directly -- no server
needed, since run_query() is a plain Python function call.

Requires: ollama serve running with qwen2.5vl:3b pulled, and Qdrant already
indexed via qdrant_vault.py.
"""

import time
from agentic_graph import run_query


def test_exact_match():
    print("\n[TEST] Exact-match document question")
    result = run_query("What is the total balance due?")
    print(f"  Answer: {result['final_answer']}")
    print(f"  Confidence: {result['confidence']} | Verified: {result['verified']}")
    assert result["final_answer"] is not None
    print("  PASS (produced an answer)")


def test_paraphrase():
    print("\n[TEST] Paraphrased question (known hard case for the old mock reasoner)")
    result = run_query("How much money is owed?")
    print(f"  Answer: {result['final_answer']}")
    print(f"  Confidence: {result['confidence']} | Verified: {result['verified']}")
    print("  (Real VLM should handle this better than the old keyword-matcher did)")


def test_unanswerable():
    print("\n[TEST] Unanswerable question")
    result = run_query("What is the CEO's phone number?")
    print(f"  Answer: {result['final_answer']}")
    print(f"  Retries used: {result['retry_count']}")
    assert result["retry_count"] <= 3, "Should not retry indefinitely"
    print("  PASS (terminated gracefully, did not loop forever)")


def test_audio_question():
    print("\n[TEST] Audio-sourced question")
    result = run_query("What was said in the recording?")
    print(f"  Modality detected: {result['modality']}")
    print(f"  Answer: {result['final_answer']}")
    print(f"  Image used: {result.get('image_path')} (should be None for audio)")
    assert result["modality"] == "audio", f"Expected audio modality, got {result['modality']}"
    assert result.get("image_path") is None, "Audio answers should not have an image attached"
    print("  PASS (correctly routed to audio, no image incorrectly attached)")


def test_response_time():
    print("\n[TEST] Response time (single query)")
    start = time.time()
    run_query("What is the total balance due?")
    elapsed = time.time() - start
    print(f"  Elapsed: {elapsed:.2f}s")
    if elapsed > 30:
        print(f"  WARNING: {elapsed:.2f}s is slow for a live demo -- consider a smaller Ollama model if this recurs")
    else:
        print("  PASS (reasonable response time)")


def test_malformed_question():
    print("\n[TEST] Empty/malformed question")
    try:
        result = run_query("")
        print(f"  Handled gracefully: {result['final_answer']}")
    except Exception as e:
        print(f"  FAIL: raised an exception instead of handling gracefully: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("STRESS TEST — Real Agentic Pipeline")
    print("=" * 60)
    print("Requires: ollama serve running, qwen2.5vl:3b pulled, Qdrant indexed\n")

    test_exact_match()
    test_paraphrase()
    test_unanswerable()
    test_audio_question()
    test_response_time()
    test_malformed_question()

    print("\n" + "=" * 60)
    print("DONE — review timings and any FAIL lines above")
    print("=" * 60)
