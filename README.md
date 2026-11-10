# cubic.ai

Local document, image, chart, and voice question answering using Ollama, FastAPI, and an embedded Qdrant index.

See [DEPLOY.md](DEPLOY.md) for setup, offline bundling, configuration, and startup instructions. Runtime dependencies are listed in `requirements.txt`; the development environment is recorded in `requirements.lock.txt` and `Pipfile.lock`.

## Repository contents

- Application backend, frontend, authentication, retrieval, and speech code
- UI assets and bundled fonts
- Evaluation, training, packaging, and verification scripts
- Project reports and deployment documentation

## Local resources

Model weights, Python environments, downloaded datasets, generated evaluation runs, archives, credentials, user chats/uploads, and local search indexes are intentionally excluded from Git. Keep or provision these resources separately using the deployment instructions. Cloning this repository alone does not install the models or prepare an offline bundle.

The existing UI and its fingerprints are preserved; see `UI_LOCK.txt`.

## Download Sovereign

See [MODEL-TRANSFER.md](MODEL-TRANSFER.md) to download and restore the exact Sovereign weights from the private GitHub release on another computer.
