"""
Zero-egress test: does the system send anything off the machine while it works?

Two independent checks run together over a realistic workload:
  1. SOCKET GUARD (in this process). Every attempt to connect to, or look up, a non-local address is recorded and
     then refused. Local addresses (127.0.0.1, ::1, localhost) are allowed, since the app talks to Ollama there.
     The guard is installed BEFORE any library is imported, so import-time phoning home is caught too.
  2. OS SAMPLER. Every 0.4 s the operating system's connection table is read (netstat) and any connection owned by
     this process to a non-local address is logged. This also sees sockets opened by native code that Python-level
     patching cannot intercept.

Workload: load the embedding and speech models; ingest PDF, Word, Excel, PowerPoint, HTML, JSON, CSV and text files;
index and search; transcribe audio; run the answering pipeline (fact, advice, summary, image) and its streaming
variant; drive the web API (sign-in, upload, ask, transcribe, saved chats). The language model is a local stand-in
because Ollama is a separate program: use --watch-processes to watch it (and its model runner) while real
questions are being asked.

    python egress_check.py                    # the workload above
    python egress_check.py --control          # negative control: re-enables online model checks; the guard MUST fire
    python egress_check.py --watch-processes ollama llama-server --seconds 180     # watch other programs; ask questions meanwhile
"""
import argparse
import errno
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_NAMES = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "", "testserver", "testclient"}


def is_local(host) -> bool:
    if host is None:
        return True
    host = str(host).strip("[]")
    if host in LOCAL_NAMES or host.lower().endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


class Guard:
    """Records and refuses non-local connections and DNS lookups made through Python's socket module."""

    def __init__(self):
        self.allowed_local, self.blocked, self.dns_blocked = 0, [], []
        self._orig = {}

    def install(self):
        guard = self
        self._orig = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
                      "getaddrinfo": socket.getaddrinfo, "gethostbyname": socket.gethostbyname}

        def check(address):
            host = address[0] if isinstance(address, tuple) else None
            if host is not None and not is_local(host):
                guard.blocked.append(f"{host}:{address[1] if len(address) > 1 else ''}")
                return False
            guard.allowed_local += 1
            return True

        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and not check(address):
                raise OSError(errno.ENETUNREACH, "blocked by the egress guard")
            return guard._orig["connect"](sock, address)

        def connect_ex(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and not check(address):
                return errno.ENETUNREACH
            return guard._orig["connect_ex"](sock, address)

        def getaddrinfo(host, *a, **k):
            if not is_local(host):
                guard.dns_blocked.append(str(host))
                raise socket.gaierror(socket.EAI_NONAME, "blocked by the egress guard")
            return guard._orig["getaddrinfo"](host, *a, **k)

        def gethostbyname(host):
            if not is_local(host):
                guard.dns_blocked.append(str(host))
                raise socket.gaierror(socket.EAI_NONAME, "blocked by the egress guard")
            return guard._orig["gethostbyname"](host)

        socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
        socket.getaddrinfo, socket.gethostbyname = getaddrinfo, gethostbyname


class OSSampler(threading.Thread):
    """Samples the OS connection table for the given process ids (or names) and keeps every non-local remote address."""

    def __init__(self, pids=None, names=None):
        super().__init__(daemon=True)
        self.pids, self.names = set(pids or []), [n.lower() for n in (names or [])]
        self.stop_flag, self.samples, self.remote = False, 0, {}
        self.seen_processes = set()

    def _pids_by_name(self):
        if not self.names:
            return set()
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        found = set()
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) > 1 and any(parts[0].lower().startswith(n) for n in self.names):
                found.add(int(parts[1]))
                self.seen_processes.add(parts[0])
        return found

    def run(self):
        while not self.stop_flag:
            watched = self.pids | self._pids_by_name()
            text = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout if os.name == "nt" else ""
            for line in text.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[0] == "TCP" and parts[-1].isdigit() and int(parts[-1]) in watched:
                    remote = parts[2].rsplit(":", 1)[0]
                    if remote not in ("0.0.0.0", "[::]", "*") and not is_local(remote):
                        self.remote[f"{remote}:{parts[2].rsplit(':', 1)[1]} ({parts[3]})"] = int(parts[-1])
            self.samples += 1
            time.sleep(0.4)


def workload():
    """Everything the product does, end to end, with a local stand-in for the language model."""
    import io
    import shutil
    import tempfile

    sandbox = os.path.join(ROOT, "eval_work", "egress")
    shutil.rmtree(sandbox, ignore_errors=True)
    os.makedirs(sandbox)
    for need in ("assets", "frontend_quietly.html", "test_audio.wav", "sample_invoice.pdf"):
        src = os.path.join(ROOT, need)
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(sandbox, need))
    os.chdir(sandbox)
    sys.path.insert(0, ROOT)
    os.environ["QUIETLY_DATA"] = os.path.join(sandbox, "data")
    steps = {}

    def step(name):
        steps[name] = "ok"
        print(f"  [{len(steps):>2}] {name}", flush=True)

    import docx
    import openpyxl
    from pptx import Presentation
    import agentic_graph as g
    import app_backend as B
    import auth
    import process_office
    import qdrant_vault as qv
    import speech
    step("imported every library of the product")

    files = {}
    d = docx.Document(); d.add_paragraph("The warranty period is 18 months from delivery."); b = io.BytesIO(); d.save(b); files["contract.docx"] = b.getvalue()
    wb = openpyxl.Workbook(); wb.active.append(["Region", "Sales"]); wb.active.append(["North", 120]); b = io.BytesIO(); wb.save(b); files["sales.xlsx"] = b.getvalue()
    p = Presentation(); s = p.slides.add_slide(p.slide_layouts[1]); s.shapes.title.text = "Roadmap"; s.placeholders[1].text = "Beta in March."; b = io.BytesIO(); p.save(b); files["plan.pptx"] = b.getvalue()
    files["page.html"] = b"<html><body><h1>FAQ</h1><p>Refunds are issued within 14 days.</p></body></html>"
    files["config.json"] = json.dumps({"server": {"port": 8443}}).encode()
    files["notes.txt"] = b"Meeting notes. The vendor contract is renewed until June."
    files["table.csv"] = b"id,item\n1,widget\n2,gadget\n"
    files["sample_invoice.pdf"] = open("sample_invoice.pdf", "rb").read()
    g.call_ollama = lambda model, prompt, image_path, n, max_pixels=None: (
        "Paying early is reasonable." if "Write about" in prompt else "$1,450.00", 0.95, 0.01)
    g.call_ollama_stream = lambda model, prompt, image_path, n, on_token, max_pixels=None: ([on_token(w + " ") for w in ("Streamed", "answer.")] and ("Streamed answer.", 0.0))
    from fastapi.testclient import TestClient
    auth.create_user("egress", "egress-test-password")
    c = TestClient(B.app)
    assert c.post("/auth/login", json={"username": "egress", "password": "egress-test-password"}).status_code == 200
    step("signed in through the web API")
    ids = {}
    for name, data in files.items():
        r = c.post("/documents/upload", files={"files": (name, data, "application/octet-stream")})
        assert r.status_code == 200, (name, r.text)
        ids[name] = r.json()["document_ids"][0]
    step(f"uploaded, read and indexed {len(files)} file types (PDF, Word, Excel, PowerPoint, HTML, JSON, CSV, text)")
    hits = qv._get_vault_singleton().search("warranty period", top_k=3)
    assert hits, "search returned nothing"
    step("embedding model loaded; semantic search ran")
    for q, doc, label in (("What is the total balance due?", ids["sample_invoice.pdf"], "fact question"),
                          ("Should we pay this invoice early? Explain why.", ids["sample_invoice.pdf"], "advice question"),
                          ("Summarize this document", ids["notes.txt"], "summary")):
        r = c.post("/query", json={"message": q, "document_id": doc, "session_id": "e"})
        assert r.status_code == 200, r.text
        step(f"answered a {label} through the web API")
    with c.stream("POST", "/query/stream", json={"message": "What is the total balance due?", "document_id": ids["sample_invoice.pdf"]}) as resp:
        list(resp.iter_lines())
    step("streamed an answer (server-sent events)")
    r = c.post("/transcribe", files={"audio": ("rec.wav", open("test_audio.wav", "rb").read(), "audio/wav")})
    assert r.status_code == 200 and r.json()["text"], r.text
    step("transcribed speech with the on-device Whisper model")
    c.put("/state", json={"chats": [{"id": 1, "title": "x"}], "settings": {}})
    c.get("/status")
    step("saved chat history; checked model-server status (local)")
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true", help="negative control: allow online model checks, the guard must fire")
    ap.add_argument("--watch-processes", nargs="*", help="watch these program names (e.g. ollama llama-server) instead of running the workload")
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "privacy"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.watch_processes:
        sampler = OSSampler(names=args.watch_processes)
        sampler.start()
        print(f"watching {args.watch_processes} for {args.seconds} s: ask questions now ...", flush=True)
        time.sleep(args.seconds)
        sampler.stop_flag = True
        verdict = {"watched": args.watch_processes, "processes_seen": sorted(sampler.seen_processes), "samples": sampler.samples, "external_connections": sampler.remote}
        json.dump(verdict, open(os.path.join(args.out, "watch.json"), "w"), indent=2)
        print(json.dumps(verdict, indent=2))
        return

    guard = Guard()
    guard.install()                                    # before anything else is imported
    if args.control:
        os.environ["ALLOW_ONLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
    sys.path.insert(0, ROOT)
    import offline  # noqa: F401
    sampler = OSSampler(pids=[os.getpid()])
    sampler.start()
    t0 = time.time()
    if args.control:
        print("CONTROL: loading the embedding model with online checks enabled; the guard should record attempts", flush=True)
        try:
            from sentence_transformers import SentenceTransformer
            SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as error:
            print("  (the model load failed because the guard refused the connection:", type(error).__name__, ")")
        steps = {"control: online model check": "attempted"}
    else:
        print("workload:", flush=True)
        steps = workload()
    sampler.stop_flag = True
    time.sleep(0.5)
    result = {"mode": "control" if args.control else "workload", "seconds": round(time.time() - t0, 1), "workload_steps_completed": len(steps),
              "python_level": {"local_connections_allowed": guard.allowed_local, "external_connection_attempts": len(guard.blocked),
                               "external_dns_lookups": len(guard.dns_blocked), "external_hosts_attempted": sorted(set(guard.blocked + guard.dns_blocked))},
              "os_level": {"connection_table_samples": sampler.samples, "external_connections_seen": sampler.remote}}
    json.dump(result, open(os.path.join(args.out, "egress_control.json" if args.control else "egress.json"), "w"), indent=2)
    print(json.dumps(result, indent=2))
    clean = not guard.blocked and not guard.dns_blocked and not sampler.remote
    if args.control:
        print("CONTROL RESULT:", "guard fired as expected (the check works)" if not clean else "guard did NOT fire: the check cannot be trusted")
        sys.exit(0 if not clean else 1)
    print("RESULT:", "no external connection attempts, no external DNS lookups, nothing external in the OS connection table" if clean else "EXTERNAL ACTIVITY DETECTED")
    sys.exit(0 if clean else 1)


if __name__ == "__main__":
    main()
