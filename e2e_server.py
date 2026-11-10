"""Test server: the real app, with fake language models (slow enough to watch the progress UI) and a test user."""
import os
import time

import shutil

shutil.rmtree("data_e2e", ignore_errors=True)   # a clean user database and chat history every run
os.environ["QUIETLY_DATA"] = "data_e2e"
import uvicorn

import agentic_graph as ag
import app_backend as B
import auth

auth.create_user("tester", "tester-password-1")


def fake(model, prompt, image_path, n, max_pixels=None):
    time.sleep(0.8)
    if "Write about" in prompt:
        return ("The total balance due is $1,450.00 (p. 1). " * 3, None, 0.01)
    return ("$1,450.00" if "balance" in prompt.lower() else "not found", 0.95, 0.01)


def fake_stream(model, prompt, image_path, n, on_token, max_pixels=None):
    text = "The total balance due is **$1,450.00** (p. 1).\n\n- It appears on the first page of the invoice.\n- No other amounts are listed."
    for word in text.split(" "):
        time.sleep(0.12)
        on_token(word + " ")
    return text, 1.0


ag.call_ollama, ag.call_ollama_stream = fake, fake_stream
uvicorn.run(B.app, host="127.0.0.1", port=8765, log_level="warning")
