"""
Offline regression test for the answering pipeline. No Ollama, no model: the model calls are replaced
by small fakes, so this checks the ROUTING and SAFETY logic (which model sees what, what is trusted,
what is flagged), not answer quality. Runs in under a minute and touches only throwaway documents.

    python test_pipeline_offline.py
"""
import json
import os
import sys

import agentic_graph as g
import qdrant_vault

from PIL import Image

PHOTO, DIAG = "zz_pt_photo", "zz_pt_diagram"
IMG = "uploaded_pdfs/zz_pt.png"
READING = ("Type: flowchart\nVisible text: Quietly Frontend; POST /query; FastAPI Backend app_backend.py; "
           "LangGraph Router; Evidence Verifier; FAIL / retry; Summarizer / Abstain; Structured JSON Cache ocr_cache/")
calls = []


def make(doc, memory=False):
    page = {"image_path": IMG, "spatial_blocks": [{"text_lines": ["x.png"]}], "raw_text_stream": "x.png"}
    if memory:
        page["visual_description"] = {"text": READING, "model": "x"}
        page["spatial_blocks"].append({"bbox": None, "text_lines": ["Visual analysis: " + READING]})
    with open(f"ocr_cache/{doc}_structured.json", "w") as f:
        json.dump({"doc_id": doc, "filename": "x.png", "pages": {"page_1": page}}, f)


def make_text_doc(doc, paragraphs):
    blocks = [{"bbox": [50, 50 + 40 * i, 500, 80 + 40 * i], "text_lines": [t]} for i, t in enumerate(paragraphs)]
    page = {"image_path": None, "spatial_blocks": blocks, "raw_text_stream": "\n".join(paragraphs)}
    with open(f"ocr_cache/{doc}_structured.json", "w") as f:
        json.dump({"doc_id": doc, "filename": doc + ".pdf", "pages": {"page_1": page}}, f)


EDU = ("B.Tech Computer Science and Engineering | ACS College of Engineering, Bengaluru 2023 - 2027, CGPA: 8.5/10 "
       "(through 7th semester), Coursework: Machine Learning, Deep Learning, Computer Vision, NLP, Data Structures")
RESUME = ["TANISHA KIRAN N Bengaluru Karnataka India", "SUMMARY B.Tech undergraduate seeking a machine learning internship",
          "EDUCATION B.Tech Computer Science ACS College of Engineering 2023 - 2027 CGPA 8.5/10 Coursework Machine Learning",
          "EXPERIENCE Research Intern Indian Statistical Institute Kolkata Sep 2025 - Nov 2025 fine-tuned CLIP on 44,000 images"]


def fake(model, prompt, image_path, n, max_pixels=None):
    calls.append({"model": model, "image": bool(image_path), "prompt": prompt})
    if "Write about" in prompt:  # the writer
        if "extracted passage" in prompt:
            if os.environ.get("INVENT"):
                return ("Her CGPA is 9.9/10 at ACS College of Engineering (p. 1).", None, 0.01)
            return ("She is studying B.Tech in Computer Science at ACS College of Engineering, Bengaluru (2023-2027), with a CGPA of 8.5/10 (p. 1).", None, 0.01)
        if "must include exactly" in prompt:
            return ("The total balance due is $1,450.00, as stated on the invoice.", None, 0.01)
        if "port" in prompt:
            return ("The diagram does not show a port." if "8000" not in prompt else "The backend runs on port 8000.", None, 0.01)
        return ("This is a flowchart of a document question answering system. " * 8, None, 0.01)
    if model == g.VL_SMALL and "Look carefully" in prompt:  # backup analyst
        return ("Type: photo\nA dog.", None, 0.01)
    if model == g.VL_LARGE:
        for start, answer in (("What type of image", "flowchart"), ("What is the title", "not found"),
                              ("List the text", "Quietly Frontend, FastAPI Backend"), ("Describe what is shown", "A flowchart"),
                              ("Reading of an image", "- backend file app_backend.py"), ("Excerpts from a document", "- Balance $1,450.00"),
                              ("List the facts visible", "Total Balance Due: $1,450.00")):
            if prompt.startswith(start):
                return (answer, 0.9, 0.01)
        if "NOTHING_HERE" in prompt:
            return ("not found", 0.9, 0.01)
        if "education" in prompt.lower() and "Coursework" in prompt:
            return (EDU, 0.83, 0.01)             # a list-length extraction, as in the tuning trace
        if "port" in prompt:
            return ("8000", 0.82, 0.01)          # the invention seen in tuning
        if "balance" in prompt.lower():
            return ("$1,450.00", 0.97, 0.01)
        if "backend file" in prompt.lower():
            return ("app_backend.py", 0.95, 0.01)
        return ("not found", 0.9, 0.01)
    return ("ok", None, 0.01)


failures = []


def check(name, condition, detail=""):
    print(("OK   " if condition else "FAIL ") + name + (f"  [{detail}]" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def main():
    Image.new("RGB", (900, 1200), "black").save(IMG)
    make(PHOTO)
    make(DIAG, memory=True)
    vault = qdrant_vault._get_vault_singleton()
    vault.index_structured_content("ocr_cache")
    g.call_ollama = fake
    g.call_ollama_stream = lambda model, prompt, image_path, n, on_token, max_pixels=None: (
        [on_token(w + " ") for w in ("Streamed", "answer", "text.")] and ("Streamed answer text.", 0.0))
    try:
        # --- routing
        check("process questions get the long path", all(g.classify_query_type(q) == "advisory" for q in (
            "Walk me through what happens until the answer comes back", "What happens when the verifier fails?", "How does a file end up in Qdrant?")))
        check("fact questions stay short", g.classify_query_type("What is the backend file called?") == "extractive")

        # --- a text document: 7B reads the text, writer composes, exact value kept, no image encoded
        calls.clear()
        r = g.run_query("What is the total balance due?", document_id="doc_test_01", use_cache=False)
        check("fact answered by the 7B from text only", [c["model"] for c in calls][0] == g.VL_LARGE and not calls[0]["image"])
        check("detailed answer keeps the exact value", "$1,450.00" in r["final_answer"] and r["short_answer"] == "$1,450.00")
        r = g.run_query("What is the total balance due?", document_id="doc_test_01", use_cache=False, detail="brief")
        check("brief mode returns the crisp fact", r["final_answer"].startswith("$1,450.00") and len(r["final_answer"]) < 40, r["final_answer"])

        # --- photo: the fine-tuned model asks itself short questions about the image; the 3B analyst is not used
        calls.clear()
        r = g.run_query("Analyze this photo", document_id=PHOTO, use_cache=False)
        sov = [c for c in calls if c["model"] == g.VL_LARGE]
        check("photo analysis goes to the sovereign reader", r["query_type"] == "visual" and len(sov) == 5 and all(c["image"] for c in sov))
        check("3B analyst did not look at the image", not any(c["model"] == g.VL_SMALL and c["image"] for c in calls))
        mem = g.load_structured(PHOTO)[0]["pages"]["page_1"].get("visual_description", {}).get("text", "")
        check("saved reading excludes the one-question answer", "Type:" in mem and "Answer to the question" not in mem)
        calls.clear()
        g.run_query("What does the backend file look like?", document_id=PHOTO, use_cache=False)
        check("a later question reuses the saved reading (no image encode)", not any(c["image"] for c in calls))

        # --- invented answers are not passed on
        r = g.run_query("What port does the backend run on?", document_id=DIAG, use_cache=False)
        check("invented port is not returned", "8000" not in r["final_answer"], r["final_answer"])
        r = g.run_query("What is the backend file called?", document_id=DIAG, use_cache=False)
        check("a grounded fact passes", "app_backend.py" in r["final_answer"] and not r["image_read_unverified"])
        make("zz_pt_new")
        vault.index_structured_content("ocr_cache")
        r = g.run_query("What port does the backend run on?", document_id="zz_pt_new", use_cache=False)
        check("first look at an unread image carries a caveat", r["image_read_unverified"] and "not cross-checked" in r["final_answer"], r["final_answer"])

        # --- summary + follow-up + ownership filter + streaming
        r = g.run_query("Summarize this document", document_id="doc_test_01", use_cache=False)
        check("summary: facts extracted by the 7B, composed by the writer", r["query_type"] == "summary" and r["verified"])
        hist = [{"question": "What is the total balance due?", "answer": "$1,450.00", "document_id": "doc_test_01"}]
        r = g.run_query("and what is its token?", history=hist, use_cache=False)
        check("follow-up stays on the previous document", r["document_id"] == "doc_test_01" and "follow-up to" in r["effective_question"])
        hits = vault.search("balance due", top_k=5, owner="someone_else")
        check("owner filter hides other users' documents but keeps shared ones", all(h.get("owner") in (None, "someone_else") for h in hits))
        events = list(g.stream_query("What is the total balance due?", document_id="doc_test_01", use_cache=False))
        kinds = [e["type"] for e in events]
        check("stream: steps then final", kinds[-1] == "final" and [e["node"] for e in events if e["type"] == "step"] == ["router", "retriever", "reasoner", "verifier", "summarizer"], kinds)

        # --- the one-page resume failure from the tuning trace
        make_text_doc("zz_pt_resume", RESUME)
        vault.index_structured_content("ocr_cache")
        calls.clear()
        r = g.run_query("What is my education?", document_id="zz_pt_resume", use_cache=False)
        check("small document: the whole text is given to the model", r["small_doc"] and "44,000 images" in r["retrieved_context"])
        check("...and no search failure can lose the answer", any("Small document" in t or "small document" in t for t in r["trace"]))
        check("a long extraction is not thrown away by the writer", r["final_answer"].startswith("She is studying B.Tech"), r["final_answer"][:80])
        check("page citation (p. 1) is not treated as an invented number", "rejected" not in " ".join(r["trace"]))
        check("no caveat for an answer found in the document's own text", not r["image_read_unverified"] and "not cross-checked" not in r["final_answer"])
        os.environ["INVENT"] = "1"
        r = g.run_query("What is my education?", document_id="zz_pt_resume", use_cache=False)
        os.environ.pop("INVENT")
        check("a writer that invents a CGPA is rejected; the extraction is returned", "9.9" not in r["final_answer"] and "8.5/10" in r["final_answer"], r["final_answer"][:90])
        calls.clear()
        r = g.run_query("What is NOTHING_HERE?", document_id="zz_pt_resume", use_cache=False)
        check("a text document is never re-read as an image on a CPU", not any(c["image"] for c in calls) and len(calls) <= 3, [(c["model"], c["image"]) for c in calls])
        check("...and says so plainly instead of guessing", "does not appear" in r["final_answer"], r["final_answer"][:80])

        # --- an answer found elsewhere in a BIG document's text is not "read from an image"
        make_text_doc("zz_pt_big", [("Filler paragraph %d about unrelated company history and logistics. " % i) * 12 for i in range(10)] + ["The warranty period is 18 months from delivery."])
        vault.index_structured_content("ocr_cache")
        st, _, _ = g._prepare_run("How long is the cover?", document_id="zz_pt_big", use_cache=False)
        st.update(query_type="extractive", retrieved_context="Filler paragraph 1 about unrelated history.", candidate_answer="18 months", confidence=0.83,
                  text_is_thin=False, image_path="uploaded_pdfs/zz_pt.png")
        st["attempts"].append({"model": g.VL_LARGE, "view": "evidence crop", "answer": "18 months", "confidence": 0.83, "uncertain": False, "seconds": 1, "error": None, "signature": []})
        st = g.verifier_node(st)
        check("answer found in the whole document text passes without a caveat", st["verified"] and not st["image_read_unverified"], st["verification_reason"])

        # --- cached answers keep the original time
        g.clear_cache()
        g.run_query("What is the total balance due?", document_id="doc_test_01")
        again = g.run_query("What is the total balance due?", document_id="doc_test_01")
        check("a cached answer reports instant time AND the original time", again["cache_hit"] and again["timings"]["total"] == 0.0 and again["timings_original"]["total"] > 0, again.get("timings_original"))
    finally:
        for doc in ("zz_pt_resume", "zz_pt_big"):
            if os.path.exists(f"ocr_cache/{doc}_structured.json"):
                os.remove(f"ocr_cache/{doc}_structured.json")
            vault.delete_document(doc)
        for doc in (PHOTO, DIAG, "zz_pt_new"):
            path = f"ocr_cache/{doc}_structured.json"
            if os.path.exists(path):
                os.remove(path)
            vault.delete_document(doc)
        if os.path.exists(IMG):
            os.remove(IMG)
    print("\n" + ("ALL PIPELINE TESTS PASSED" if not failures else f"{len(failures)} FAILED: {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
