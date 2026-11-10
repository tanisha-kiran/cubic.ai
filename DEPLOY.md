# cubic.ai: running and deploying the offline demo

cubic.ai answers questions about your documents, photos and charts, and takes spoken questions, with
**no internet and no cloud**. Everything (language models, search index, speech recognition, the web
page itself) runs on the computer it is installed on.

The web page is `frontend_quietly.html` plus the logo files in `assets\` (both are served by the app and copied into the
offline bundle). The look follows the logo: black and deep blue in dark mode, beige and blue in light mode.

## Run it on this PC

```powershell
powershell -ExecutionPolicy Bypass -File .\start_all.ps1        # starts the models + the web app, opens the browser
powershell -ExecutionPolicy Bypass -File .\stop_all.ps1         # stops everything and frees the CPU and memory
```

The first start creates an administrator account and prints its password (also saved in
`data\first_run_credentials.txt`; delete that file after signing in). Add people with:

```powershell
.venv\Scripts\python.exe manage_users.py add alice          # or docvqa_env\Scripts\python.exe on the dev machine
.venv\Scripts\python.exe manage_users.py add bob --admin    # admins can see every user's documents
.venv\Scripts\python.exe manage_users.py list
```

Each person only sees their own documents (plus the shared samples). Their chats are saved per person
in `data\chats\`.

## Install on a computer with no internet

On a computer that **has** internet and a working cubic.ai:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_offline_bundle.ps1 `
    -OllamaInstaller "C:\path\OllamaSetup.exe" -PythonInstaller "C:\path\python-3.12.x-amd64.exe"
```

This makes the folder `offline_bundle\` (about 10 GB): the app, every Python package as a wheel, the
AI models and the installers. Copy it to the other computer (USB drive or network share), then there:

1. Install Python (the installer is in the bundle; tick **Add python.exe to PATH**). It must be the
   same minor version as `PYTHON_VERSION.txt`.
2. `powershell -ExecutionPolicy Bypass -File .\install_offline.ps1` (add `-VerifyModels` to re-hash
   the model files). It installs the packages from the bundle, installs Ollama, copies the models into
   place and runs `verify_install.py`.
3. `powershell -ExecutionPolicy Bypass -File .\start_all.ps1`

`verify_install.py` can be run any time: it lists what is installed and what is missing, and it loads
the embedding model in strict offline mode to prove nothing needs the internet.

## Use it from other devices (phones, laptops on the same Wi-Fi)

```powershell
powershell -ExecutionPolicy Bypass -File .\start_all.ps1 -Lan
```

* This always uses **HTTPS**. Browsers refuse the microphone on plain `http://` addresses other than
  `localhost`, and sign-in passwords would otherwise cross the network in clear text.
* The certificate is made on the machine (`make_cert.py`). Browsers warn once because no public
  authority signed it: choose *Advanced → Continue*. To remove the warning on a device, import
  `data\certs\cert.pem` into its trusted certificates.
* Windows may ask to allow Python through the firewall: allow it on **private** networks only.
* The app refuses to listen on the network with sign-in turned off.

## What to expect on a laptop with no GPU

Measured on an i3-1125G4 (4 cores, 24 GB RAM, no GPU):

| Question | Time |
|---|---|
| A fact from a PDF / Word / Excel file (text is already extracted) | about 10-30 s |
| An explanation or summary of a text document | about 1-2 min (the longer written answer is the slow part) |
| The first look at a new photo, chart or diagram | several minutes (the vision model reads it on the CPU) |
| Speech to text (a short question) | a few seconds |

For more than a demo, run it on a computer with a GPU (a 12 GB+ graphics card should bring the
image questions down to seconds; this was not measured here). The app detects a GPU automatically.

## Security notes

* Passwords are salted PBKDF2 hashes; sessions are signed, `HttpOnly`, `SameSite` cookies (`Secure`
  over HTTPS). Five wrong passwords lock that address out for a minute.
* One user cannot read, search, cite or delete another user's documents (checked by automated tests).
* Everything the models see stays on this machine. The only network use is the local link between
  the web app and Ollama (`localhost:11434`).
* Files on disk (`uploaded_pdfs`, `ocr_cache`, `data`) are **not encrypted**. Protect the disk
  (BitLocker) if the machine can be lost or shared.
* Uploads are limited to 40 MB each (`MAX_UPLOAD_MB`). Voice recordings to 25 MB.

## Settings you may want (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `ANSWER_DETAIL` | `detailed` | `brief` gives just the fact |
| `ALLOW_LARGE_TIER` | off on CPU | allow the 7B on every question in the cascade mode |
| `WHISPER_MODEL` | `base` | `tiny` is faster, `small` is more accurate |
| `QUIETLY_DATA` | `data` | where users, chats and certificates are kept |
| `QUIETLY_AUTH` | `on` | `off` = no sign-in, **this PC only** (the app refuses to share it) |
| `ALLOW_ONLINE` | off | `1` lets libraries download models (only when preparing a bundle) |

## Checking the install and the demo

```powershell
python verify_install.py          # is this machine ready?
python e2e_server.py              # (one window) the real app with stand-in models and a test user
python e2e_browser.py             # (another window) drives a real browser through sign-in, upload, streaming,
                                  #  source highlight, voice and light mode; prints a PASS line per step
python check_qa.py --list         # then: python check_qa.py --doc <id> --file qa_checks\diagram.jsonl
```

## Troubleshooting

* **"Model server not running"** (amber chip): run `start_all.ps1`, or `start_ollama_lowpower.ps1`.
* **Microphone does nothing**: use `http://localhost:8000` on the same PC, or `https://` from other devices.
* **Answers are very slow**: close other programs; the vision model uses most of the CPU. See the table above.
* **Disk full errors**: models need ~10 GB and each page of every upload is stored as an image.
* **Forgot the admin password**: `manage_users.py passwd admin`.
