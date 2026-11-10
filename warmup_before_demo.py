"""Warm Ollama models before a live demo.

Usage:
    python warmup_before_demo.py
    python warmup_before_demo.py --image documents/example_page.png
"""

import argparse
import base64
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODELS = ("qwen2.5vl:3b", "sovereign-qwen")


def warm_model(model_name, image_path=None):
    payload = {
        "model": model_name,
        "prompt": "Reply with exactly: warm",
        "stream": False,
        "keep_alive": "60m",
        "options": {"num_predict": 8, "temperature": 0.0},
    }
    if image_path:
        payload["images"] = [base64.b64encode(image_path.read_bytes()).decode("ascii")]
        payload["prompt"] = "Reply with exactly: vision-warm"

    timeout = 300 if model_name == "sovereign-qwen" else 60
    response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    response.raise_for_status()
    result = response.json().get("response", "").strip()
    print(f"{model_name}: warmed ({result!r})")


def main():
    parser = argparse.ArgumentParser(description="Warm local Ollama models before a demo")
    parser.add_argument("--image", type=Path, help="Optional image to warm vision input")
    args = parser.parse_args()
    if args.image and not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")

    for model_name in MODELS:
        warm_model(model_name, args.image)


if __name__ == "__main__":
    main()
