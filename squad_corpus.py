"""
A text-native PDF corpus built from SQuAD v2 (Wikipedia articles with questions), used to measure retrieval and
text question answering on documents that have a real text layer.

Why this exists: the image benchmarks (DocVQA, ChartQA, InfographicVQA) are pictures with no text layer, so
retrieval over extracted text cannot be evaluated on them. SQuAD gives questions whose answer location is known
exactly (character offset in a paragraph), so gold evidence can be labelled automatically instead of by hand.

Each article becomes one multi-page PDF (one paragraph per text block, like a normal report). The PDFs are then
ingested with the product's own code (process_backend -> merge_blocks -> Qdrant), nothing is simulated.
"""
import os
import random
import re
import unicodedata

import fitz  # PyMuPDF

PAGE_W, PAGE_H, MARGIN = 595, 842, 54
FONT, SIZE = "helv", 10.0


def pdf_text(text: str) -> str:
    """What PyMuPDF's built-in Latin font can actually draw: fold accents, drop everything else to '?'."""
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return "".join(c if (c == "\n" or 32 <= ord(c) < 127) else "?" for c in folded)


def alnum(text: str) -> str:
    """Lower-case letters and digits only: robust to line wraps, spacing and punctuation differences."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def slug(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:40]


def load_squad_v2(cache_dir: str):
    os.environ.setdefault("HF_DATASETS_CACHE", cache_dir)
    from datasets import load_dataset
    return load_dataset("rajpurkar/squad_v2", split="validation", cache_dir=cache_dir)


def _wrap_lines(text: str, width: float) -> int:
    lines, current = 1, ""
    for word in text.split():
        trial = (current + " " + word).strip()
        if fitz.get_text_length(trial, fontname=FONT, fontsize=SIZE) > width and current:
            lines, current = lines + 1, word
        else:
            current = trial
    return lines


def write_pdf(title: str, paragraphs: list, path: str) -> int:
    """One article -> one PDF; returns the number of pages."""
    doc = fitz.open()
    page, y = doc.new_page(width=PAGE_W, height=PAGE_H), MARGIN
    width = PAGE_W - 2 * MARGIN

    def put(text, size, gap, bold=False):
        nonlocal page, y
        name = "hebo" if bold else FONT
        lines = _wrap_lines(text, width) if not bold else 1
        height = lines * size * 1.3 + 6
        if y + height > PAGE_H - MARGIN:
            page, y = doc.new_page(width=PAGE_W, height=PAGE_H), MARGIN
        for extra in range(0, 8):
            rect = fitz.Rect(MARGIN, y, MARGIN + width, y + height + extra * size)
            if page.insert_textbox(rect, text, fontsize=size, fontname=name) >= 0:
                y += height + extra * size + gap
                return
        raise RuntimeError("paragraph did not fit on a page")

    put(pdf_text(title), 16, 10, bold=True)
    for paragraph in paragraphs:
        put(pdf_text(paragraph), SIZE, 9)
    doc.save(path)
    pages = len(doc)
    doc.close()
    return pages


def build_corpus(work_dir: str, n_articles: int = 12, seed: int = 7, cache_dir: str = None):
    """
    Returns (articles, rows):
      articles: {doc_id: {"title", "paragraphs", "pdf", "pages"}}
      rows: one dict per question of the chosen articles
            {id, doc_id, question, answers [str], answerable, context, window (evidence text around the answer)}
    """
    cache_dir = cache_dir or os.path.join(os.path.dirname(os.path.abspath(work_dir)), "hf_datasets")
    ds = load_squad_v2(cache_dir)
    titles = sorted(set(ds["title"]))
    random.Random(seed).shuffle(titles)
    chosen = titles[:n_articles]
    pdf_dir = os.path.join(work_dir, "pdfs")
    os.makedirs(pdf_dir, exist_ok=True)

    articles = {t: {"paragraphs": []} for t in chosen}
    for title, context in zip(ds["title"], ds["context"]):
        if title in articles and context not in articles[title]["paragraphs"]:
            articles[title]["paragraphs"].append(context)

    out, doc_of = {}, {}
    for title in chosen:
        doc_id = "squad_" + slug(title)
        path = os.path.join(pdf_dir, doc_id + ".pdf")
        pages = write_pdf(title, articles[title]["paragraphs"], path)
        out[doc_id] = {"title": title, "paragraphs": articles[title]["paragraphs"], "pdf": path, "pages": pages}
        doc_of[title] = doc_id

    rows = []
    for rec in ds:
        if rec["title"] not in doc_of:
            continue
        answers = list(rec["answers"]["text"])
        starts = list(rec["answers"]["answer_start"])
        window = None
        if answers:
            s, a = starts[0], answers[0]
            window = pdf_text(rec["context"][max(0, s - 60): s + len(a) + 60])
        rows.append({"id": rec["id"], "doc_id": doc_of[rec["title"]], "question": rec["question"], "answers": [pdf_text(a) for a in answers],
                     "answerable": bool(answers), "context": pdf_text(rec["context"]), "window": window})
    return out, rows
