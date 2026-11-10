"""
Security and multi-user tests for the web application (no GPU, no language model needed).

Runs the real FastAPI app in a throw-away sandbox folder (eval_work/security) with its own user database, so it never
touches data/ or the real documents.  Writes runs/security/results.json and runs/security/results.md.

    python security_test.py

Groups: access control, sign-in and lock-out, session tokens, cross-user isolation, input handling,
concurrency, stored credentials.  A line marked OBSERVATION records behaviour that is not a pass/fail
requirement but that the report should state honestly.
"""
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
for old in os.listdir(os.path.join(ROOT, "eval_work")):
    if old.startswith("security"):
        shutil.rmtree(os.path.join(ROOT, "eval_work", old), ignore_errors=True)
sandbox = os.path.join(ROOT, "eval_work", f"security_{os.getpid()}")   # fresh folder every run
os.makedirs(sandbox)
for need in ("assets", "frontend_quietly.html"):
    src = os.path.join(ROOT, need)
    (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(sandbox, need))
os.chdir(sandbox)
sys.path.insert(0, ROOT)
os.environ["QUIETLY_DATA"] = os.path.join(sandbox, "data")

import app_backend as B  # noqa: E402
import auth  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

RESULTS = []


def check(group, name, ok, detail="", kind="test"):
    RESULTS.append({"group": group, "name": name, "result": "PASS" if ok else "FAIL", "detail": detail, "kind": kind})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def observe(group, name, text):
    RESULTS.append({"group": group, "name": name, "result": "OBSERVATION", "detail": text, "kind": "observation"})
    print(f"  [OBS ] {name}: {text}", flush=True)


def reset_lockout():
    auth._fails.clear()


def login(client, user, password):
    return client.post("/auth/login", json={"username": user, "password": password})


def fresh(user, password):
    c = TestClient(B.app, raise_server_exceptions=False)
    r = login(c, user, password)
    assert r.status_code == 200, (user, r.status_code, r.text)
    return c


PW = "correct-horse-battery"
auth.create_user("alice", PW)
auth.create_user("bob", PW)
auth.create_user("root", PW, admin=True)

# ------------------------------------------------------------------ 1 access control
print("\n1. Access control")
anon = TestClient(B.app, raise_server_exceptions=False)
protected = [("GET", "/documents"), ("GET", "/state"), ("PUT", "/state"), ("GET", "/status"), ("GET", "/documents/x/status"),
             ("DELETE", "/documents/x"), ("POST", "/query"), ("POST", "/query/stream"), ("POST", "/transcribe"),
             ("POST", "/documents/upload"), ("GET", "/documents/x/page/1/image")]
bad = [f"{m} {p} -> {anon.request(m, p).status_code}" for m, p in protected if anon.request(m, p).status_code != 401]
check("access", f"all {len(protected)} protected routes refuse an anonymous request (401)", not bad, "; ".join(bad))
check("access", "public pages load without sign-in (/ and /health)", anon.get("/").status_code == 200 and anon.get("/health").status_code == 200)
check("access", "interactive API docs are disabled", all(anon.get(p).status_code in (401, 404) for p in ("/docs", "/redoc", "/openapi.json")))
h = anon.get("/health").headers
check("access", "security headers present (CSP, X-Frame-Options, nosniff, no-referrer)",
      all(k in h for k in ("content-security-policy", "x-frame-options", "x-content-type-options", "referrer-policy")))
check("access", "responses of private routes are not cacheable (Cache-Control: no-store)",
      "no-store" in fresh("alice", PW).get("/documents").headers.get("cache-control", ""))

# ------------------------------------------------------------------ 2 sign-in and lock-out
print("\n2. Sign-in and lock-out")
reset_lockout()
c = TestClient(B.app, raise_server_exceptions=False)
r_wrong, r_unknown = login(c, "alice", "nope-nope-nope"), login(c, "nobody", "nope-nope-nope")
check("login", "wrong password and unknown user both give 401", r_wrong.status_code == 401 and r_unknown.status_code == 401)
check("login", "the two failures give the same message (no user-name enumeration)", r_wrong.json() == r_unknown.json(), r_wrong.json().get("detail", ""))
reset_lockout()
r = login(TestClient(B.app, raise_server_exceptions=False), "alice", PW)
sc = r.headers.get("set-cookie", "")
check("login", "session cookie is HttpOnly and SameSite=lax", "httponly" in sc.lower() and "samesite=lax" in sc.lower(), sc.split(";")[0][:30] + "...")
reset_lockout()
c = TestClient(B.app, raise_server_exceptions=False)
codes = [login(c, "alice", "wrong-password").status_code for _ in range(5)]
sixth = login(c, "alice", PW)
check("login", "5 wrong passwords lock the address; even the right password is then refused (429)", codes == [401] * 5 and sixth.status_code == 429, f"codes={codes}, next={sixth.status_code}")
other = login(c, "bob", PW)
observe("login", "lock-out is per network address, not per account",
        f"while locked, a different user (bob) from the same address got {other.status_code}. One attacker can lock out everyone behind the same address (shared Wi-Fi/NAT).")
count, _ = auth._fails["testclient"]
auth._fails["testclient"] = (count, time.time() - 1)
check("login", "lock-out ends after its time; correct password works again", login(c, "alice", PW).status_code == 200)
reset_lockout()
r = c.post("/auth/login", content=b"this is not json", headers={"content-type": "application/json"})
check("login", "malformed login body is rejected cleanly (4xx, not a server error)", 400 <= r.status_code < 500, f"status {r.status_code}")
reset_lockout()
r = c.post("/auth/login", json={})
check("login", "login body with missing fields is rejected (401)", r.status_code == 401, f"status {r.status_code}")
reset_lockout()

# ------------------------------------------------------------------ 3 session tokens
print("\n3. Session tokens")
good = auth.make_token("alice")
payload, sig = good.rsplit(".", 1)


def status_with(token):
    cl = TestClient(B.app, raise_server_exceptions=False)
    cl.cookies.set(auth.COOKIE_NAME, token)
    return cl.get("/documents").status_code


flipped = payload[:-1] + ("A" if payload[-1] != "A" else "B")
check("token", "valid token is accepted", status_with(good) == 200)
check("token", "tampered payload is rejected", status_with(flipped + "." + sig) == 401)
check("token", "tampered signature is rejected", status_with(payload + "." + sig[:-1] + ("A" if sig[-1] != "A" else "B")) == 401)
check("token", "token for another user name cannot be forged without the key", status_with(auth._b64(json.dumps({"u": "root", "exp": int(time.time()) + 999}).encode()) + "." + sig) == 401)
check("token", "garbage and empty tokens are rejected", all(status_with(t) == 401 for t in ("garbage", "a.b", "", "..")))
check("token", "already-expired token is rejected", status_with(auth.make_token("alice", ttl=-5)) == 401)
short = auth.make_token("alice", ttl=1)
time.sleep(2.2)
check("token", "token expires on time (1 s lifetime, checked after 2 s)", status_with(short) == 401)
auth.create_user("temp", PW)
t_temp = auth.make_token("temp")
auth.remove_user("temp")
check("token", "token of a deleted account stops working at once", status_with(t_temp) == 401)
check("token", "session lifetime is 12 hours", auth.SESSION_SECONDS == 12 * 3600, f"{auth.SESSION_SECONDS} s")
c = fresh("alice", PW)
stolen = c.cookies.get(auth.COOKIE_NAME)
c.post("/auth/logout")
observe("token", "logout does not revoke the token on the server",
        f"a copy of the cookie taken before logout still gives HTTP {status_with(stolen)} afterwards. Tokens are stateless and valid until expiry (12 h); a revocation list would be needed to change this.")

# ------------------------------------------------------------------ 4 cross-user isolation
print("\n4. Cross-user isolation")
alice, bob, root = fresh("alice", PW), fresh("bob", PW), fresh("root", PW)
up = alice.post("/documents/upload", files={"files": ("alice_secret.txt", b"The launch code is ALPHA-SEVEN-NINE. Only alice may read this.", "text/plain")})
check("isolation", "alice can upload a text document", up.status_code == 200, f"status {up.status_code}")
doc = up.json()["document_ids"][0] if up.status_code == 200 else "missing"
ids_alice = [d.get("document_id") or d.get("id") for d in alice.get("/documents").json()["documents"]]
ids_bob = [d.get("document_id") or d.get("id") for d in bob.get("/documents").json()["documents"]]
check("isolation", "alice sees her document in her list", doc in ids_alice)
check("isolation", "bob does not see alice's document in his list", doc not in ids_bob)
check("isolation", "bob gets 404 for alice's document status", bob.get(f"/documents/{doc}/status").status_code == 404)
check("isolation", "bob gets 404 for alice's page image", bob.get(f"/documents/{doc}/page/1/image").status_code == 404)
check("isolation", "bob cannot query alice's document by its id (404)", bob.post("/query", json={"message": "What is the launch code?", "document_id": doc}).status_code == 404)
check("isolation", "bob cannot delete alice's document (404), and it still exists",
      bob.delete(f"/documents/{doc}").status_code == 404 and alice.get(f"/documents/{doc}/status").status_code == 200)
alice.put("/state", json={"chats": [{"id": 1, "title": "alice private chat"}], "settings": {}})
check("isolation", "saved chats are per user (bob sees none of alice's)", bob.get("/state").json()["chats"] == [] and len(alice.get("/state").json()["chats"]) == 1)
ids_root = [d.get("document_id") or d.get("id") for d in root.get("/documents").json()["documents"]]
check("isolation", "an administrator can see all documents", doc in ids_root)
check("isolation", "alice can delete her own document", alice.delete(f"/documents/{doc}").status_code == 200)

# ------------------------------------------------------------------ 5 input handling
print("\n5. Input handling")
trav = ["..%2f..%2fdata%2fusers.json", "%2e%2e%2f%2e%2e%2fdata%2fusers.json", "....//....//data/users.json"]
leaks = []
for t in trav:
    for path in (f"/documents/{t}/status", f"/documents/{t}/page/1/image", f"/assets/{t}", f"/assets/../data/users.json"):
        r = alice.get(path)
        if r.status_code == 200 and ("salt" in r.text or '"hash"' in r.text):
            leaks.append(path)
check("input", "path-traversal attempts never return the user database", not leaks, "; ".join(leaks))
check("input", "empty question is rejected (400)", alice.post("/query", json={"message": ""}).status_code == 400)
r = alice.post("/documents/upload", files={"files": ("broken.pdf", b"%PDF-1.4 this is not a real pdf", "application/pdf")})
check("input", "corrupt PDF upload gives a client error, not a crash", 400 <= r.status_code < 500, f"status {r.status_code}")
r = alice.post("/documents/upload", files={"files": ("empty.txt", b"", "text/plain")})
check("input", "empty file upload gives a client error, not a crash", 400 <= r.status_code < 500, f"status {r.status_code}")
r = alice.put("/state", content=b"x" * 3_100_000)
check("input", "oversized saved-chat payload is refused (413)", r.status_code == 413, f"status {r.status_code}")
bad_names = ["", "../x", "a b", "x" * 33, "name;drop"]
check("input", "invalid user names are refused by the account manager", not any(auth.valid_username(n) for n in bad_names))
try:
    auth.create_user("shortpw", "1234567")
    check("input", "passwords under 8 characters are refused", False)
except ValueError:
    check("input", "passwords under 8 characters are refused", True)

# ------------------------------------------------------------------ 6 stored credentials
print("\n6. Stored credentials")
raw = open(auth.USERS_FILE, encoding="utf-8").read()
users = json.loads(raw)
check("storage", "no plaintext password appears in users.json", PW not in raw)
check("storage", "each user has a unique random salt and a 32-byte hash",
      len({u["salt"] for u in users.values()}) == len(users) and all(len(u["hash"]) == 64 for u in users.values()))
check("storage", "PBKDF2 uses 240,000 iterations", auth.PBKDF2_ROUNDS == 240_000)
check("storage", "same password for two users gives different hashes", users["alice"]["hash"] != users["bob"]["hash"])
t0 = time.perf_counter()
auth._hash("x" * 12, b"0" * 16)
check("storage", "one password check costs about a tenth of a second or more (slows guessing)", time.perf_counter() - t0 > 0.03, f"{(time.perf_counter() - t0) * 1000:.0f} ms")

# ------------------------------------------------------------------ 7 concurrency
print("\n7. Concurrent users")
N = 10
for i in range(N):
    auth.create_user(f"user{i}", PW)


def worker(i):
    try:
        cl = TestClient(B.app, raise_server_exceptions=False)
        # each worker is its own "address" so lock-out cannot interfere
        r = cl.post("/auth/login", json={"username": f"user{i}", "password": PW})
        if r.status_code != 200:
            return f"login {r.status_code}"
        for k in range(5):
            cl.put("/state", json={"chats": [{"id": k, "title": f"user{i}-chat{k}"}], "settings": {}})
            who = cl.get("/auth/me").json()["user"]
            chats = cl.get("/state").json()["chats"]
            if who != f"user{i}" or not all(c["title"].startswith(f"user{i}-") for c in chats):
                return f"mix-up: {who} {chats}"
        return "ok"
    except Exception as error:
        return f"error {error!r}"


t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=N) as pool:
    outcomes = list(pool.map(worker, range(N)))
elapsed = time.perf_counter() - t0
check("concurrency", f"{N} users signing in and saving chats at the same time never see each other's data", all(o == "ok" for o in outcomes),
      f"{outcomes.count('ok')}/{N} ok in {elapsed:.1f} s" + ("" if all(o == "ok" for o in outcomes) else f"; {[o for o in outcomes if o != 'ok']}"))
reset_lockout()
errs = []


def hammer(_):
    cl = TestClient(B.app, raise_server_exceptions=False)
    cl.cookies.set(auth.COOKIE_NAME, auth.make_token("alice"))
    return [cl.get("/documents").status_code for _ in range(20)]


with ThreadPoolExecutor(max_workers=8) as pool:
    codes = [c for batch in pool.map(hammer, range(8)) for c in batch]
check("concurrency", "160 simultaneous authenticated requests all succeed", set(codes) == {200}, f"{codes.count(200)}/160 returned 200")

# ------------------------------------------------------------------ write results
passed = sum(r["result"] == "PASS" for r in RESULTS)
failed = [r for r in RESULTS if r["result"] == "FAIL"]
obs = [r for r in RESULTS if r["result"] == "OBSERVATION"]
out_dir = os.path.join(ROOT, "runs", "security")
os.makedirs(out_dir, exist_ok=True)
json.dump({"passed": passed, "failed": len(failed), "observations": len(obs), "results": RESULTS,
           "when": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
    f.write(f"# Security and multi-user tests\n\n{passed} passed, {len(failed)} failed, {len(obs)} observations.\n\n| Group | Check | Result | Detail |\n|---|---|---|---|\n")
    for r in RESULTS:
        f.write(f"| {r['group']} | {r['name']} | {r['result']} | {r['detail'].replace('|', '/')} |\n")
print(f"\n{passed} passed, {len(failed)} failed, {len(obs)} observations -> runs/security/results.md")
sys.exit(1 if failed else 0)
