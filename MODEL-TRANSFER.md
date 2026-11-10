# Use Sovereign on another computer

The exact local model weights are distributed through the private [sovereign-v1 release](https://github.com/tanisha-kiran/cubic.ai/releases/tag/sovereign-v1). They are not included in `git clone` or GitHub's source ZIP.

## Download and restore

Install Git, GitHub CLI, Python 3.12, and Ollama. Sign in with an account that can access this private repository. Allow about 20 GB of free disk space for downloads, restored weights, and Ollama's copy.

```powershell
gh auth login
gh repo clone tanisha-kiran/cubic.ai
cd cubic.ai
gh release download sovereign-v1 --repo tanisha-kiran/cubic.ai --dir model-download
python scripts/restore_sovereign.py --assets model-download --output .
ollama create sovereign-qwen -f Modelfile.sovereign
ollama list
ollama run sovereign-qwen
```

The restore script verifies each part and the complete SHA-256 checksums. It refuses to overwrite a different existing model. Re-running it skips files that already match. Keep all model parts together; they are byte segments, not independently usable GGUF files.

Ollama must be running for `ollama create` and `ollama run`. The create command imports your existing fine-tuned weights; it does not retrain or download a replacement model. This app uses `sovereign-qwen:latest` as its default reasoner.

Alternatively, sign in to GitHub in your browser and download every asset from the release into `model-download`, then run the restore and Ollama commands above. The original weight filenames are `sovereign-qwen-Q4_K_M.gguf` and `mmproj-f16.gguf`.

## Full application

See [DEPLOY.md](DEPLOY.md) for application dependencies and the other local models/caches needed by the full pipeline. This release transfers Sovereign and its vision projector; it does not bundle the entire Python environment or the other models.
