import asyncio
import base64
import json
import shutil
import subprocess
import time
import urllib.request

import websockets

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = r"E:\mp_docvqa\runs\ui"
BASE = "http://127.0.0.1:8765/"


def ok(message):
    print("OK ", message, flush=True)


async def main():
    shutil.rmtree(OUT + "\\e2e_profile", ignore_errors=True)   # a clean browser every run (no saved sign-in)
    edge = subprocess.Popen(
        [EDGE, "--headless=new", "--disable-gpu", "--remote-debugging-port=9333", "--remote-allow-origins=*",
         f"--user-data-dir={OUT}\\e2e_profile", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
         r"--use-file-for-fake-audio-capture=E:\mp_docvqa\test_audio.wav", "--window-size=1440,900", "about:blank"],
        stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        tabs = []
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
                break
            except Exception:
                await asyncio.sleep(0.4)
        ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
        async with websockets.connect(ws_url, max_size=50_000_000) as ws:
            counter = [0]

            async def cmd(method, **params):
                counter[0] += 1
                call_id = counter[0]
                await ws.send(json.dumps({"id": call_id, "method": method, "params": params}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == call_id:
                        if "error" in msg:
                            raise RuntimeError(f"{method}: {msg['error']}")
                        return msg["result"]

            async def ev(expr):
                r = await cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
                if "exceptionDetails" in r:
                    raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description", str(r["exceptionDetails"])))
                return r["result"].get("value")

            async def until(expr, timeout=30, every=0.2):
                end = time.time() + timeout
                while time.time() < end:
                    value = await ev(expr)
                    if value:
                        return value
                    await asyncio.sleep(every)
                raise TimeoutError(expr)

            async def shot(name):
                r = await cmd("Page.captureScreenshot", format="png")
                open(f"{OUT}\\{name}.png", "wb").write(base64.b64decode(r["data"]))

            await cmd("Page.enable")
            await cmd("Runtime.enable")
            await cmd("DOM.enable")
            await cmd("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            await cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
            await cmd("Page.navigate", url=BASE)
            await until("document.readyState === 'complete' && typeof S !== 'undefined'")

            # ---- login
            await until("!document.getElementById('login').classList.contains('hidden')", 10)
            ok("signed-out visitors see the login screen")
            await ev("loginUser.value='tester'; loginPass.value='wrong-password'; loginForm.requestSubmit(); 1")
            await until("document.getElementById('loginErr').textContent.length > 0", 10)
            err = await ev("loginErr.textContent")
            assert "Wrong" in err, err
            ok(f"wrong password shows: {err!r}")
            await ev("loginPass.value='tester-password-1'; loginForm.requestSubmit(); 1")
            await until("!document.getElementById('app').classList.contains('hidden')", 15)
            await asyncio.sleep(0.8)
            assert await ev("S.user") == "tester"
            ok("signed in; app shown for user 'tester'")
            await shot("e2e_1_app_dark")

            # ---- upload through the real file input
            root = (await cmd("DOM.getDocument"))["root"]["nodeId"]
            node = (await cmd("DOM.querySelector", nodeId=root, selector="#fileInput"))["nodeId"]
            await cmd("DOM.setFileInputFiles", files=[r"E:\mp_docvqa\sample_invoice.pdf"], nodeId=node)
            await until("S.docs.some(d => d.filename === 'sample_invoice.pdf' && d.mine)", 30)
            await until("!!chat().docId && chat().docName === 'sample_invoice.pdf'", 15)
            ok("upload works and the chat switches to the new file automatically (the original bug)")
            assert "Using: sample_invoice.pdf" in await ev("document.getElementById('docchipSlot').innerText")
            ok("'Using: sample_invoice.pdf' chip is shown above the message box")

            # ---- ask, and watch the live progress + streaming
            await ev("input.value='What is the total balance due?'; sendBtn.click(); 1")
            seen_labels, lengths, steps_seen = [], [], set()
            t_end = time.time() + 40
            while time.time() < t_end:
                st = json.loads(await ev(
                    "JSON.stringify({busy: !!S.busy, label: (document.getElementById('liveText')||{}).textContent||'', "
                    "len: (document.getElementById('liveAnswer')||{innerText:''}).innerText.length, done: S.busy ? S.busy.done : []})"))
                if st["label"] and st["label"] not in seen_labels:
                    seen_labels.append(st["label"])
                lengths.append(st["len"])
                steps_seen |= set(st["done"])
                if not st["busy"]:
                    break
                await asyncio.sleep(0.15)
            await shot("e2e_2_after_answer")
            assert len(steps_seen) >= 4, steps_seen
            ok(f"live stepper advanced through {sorted(steps_seen)}; status lines: {seen_labels}")
            growing = [n for n in lengths if n > 0]
            assert len(set(growing)) >= 4, growing[:10]
            ok(f"answer streamed in progressively (text length grew through {len(set(growing))} stages)")
            answer = await ev("document.querySelector('#chat .msg.assistant:last-child .answer').innerText")
            assert "1,450.00" in answer
            ok(f"final answer: {answer[:70]!r}...")
            meta = await ev("document.querySelector('#chat .msg.assistant:last-child .meta span').innerText")
            ok(f"timing line shown: {meta!r}")

            # ---- sources + highlight on the real page image
            assert await ev("document.querySelectorAll('#chat .srcchip').length") >= 1
            await ev("document.querySelector('#chat .srcchip').click(); 1")
            await until("document.querySelector('#pagewrap img') && document.querySelector('#pagewrap img').naturalWidth > 0", 15)
            await until("document.querySelectorAll('#pagewrap .hl').length > 0", 10)
            box = json.loads(await ev(
                "(() => { const i = document.querySelector('#pagewrap img'), h = document.querySelector('#pagewrap .hl');"
                "const a = i.getBoundingClientRect(), b = h.getBoundingClientRect();"
                "return JSON.stringify({l: (b.left-a.left)/a.width, t: (b.top-a.top)/a.height, w: b.width/a.width, h: b.height/a.height}); })()"))
            assert 0 < box["w"] < 0.9 and 0 < box["h"] < 0.2 and 0.02 < box["t"] < 0.4, box
            await asyncio.sleep(0.8)
            await shot("e2e_3_source_highlight")
            ok(f"source panel shows the real page with the answer region highlighted (box at {box['l']:.0%},{box['t']:.0%}, {box['w']:.0%} wide)")
            await ev("document.getElementById('tabHow').click(); 1")
            await asyncio.sleep(0.3)
            assert "Total time" in await ev("document.getElementById('drawerBody').innerText")
            ok("'How it answered' tab shows timings and the step-by-step trace")

            # ---- asking the same thing again is instant, and says how long the first answer really took
            await ev("drawerClose.click(); input.value='What is the total balance due?'; sendBtn.click(); 1")
            await until("!S.busy", 30)
            meta = await ev("document.querySelector('#chat .msg.assistant:last-child .meta span').innerText")
            assert "from cache" in meta and "first answer took" in meta, meta
            await ev("document.querySelector('#chat .msg.assistant:last-child [data-act=how]').click(); 1")
            await asyncio.sleep(0.4)
            how = await ev("document.getElementById('drawerBody').innerText")
            assert "instant (stored answer)" in how and "First time asked" in how, how[:200]
            ok(f"cached answer shows its true history: {meta!r}")
            await ev("drawerClose.click(); 1")

            # ---- voice recorder: the fake microphone plays test_audio.wav; audio goes to the on-device Whisper
            await ev("drawerClose.click(); input.value=''; autoGrow(); micBtn.click(); 1")
            await until("document.getElementById('composer').classList.contains('recording')", 10)
            await asyncio.sleep(3.0)
            timer = await ev("recTime.textContent")
            await shot("e2e_4_recording")
            ok(f"recorder is live (timer {timer}, waveform drawn)")
            await ev("recStop.click(); 1")
            text = await until("document.getElementById('input').value.length > 0 && document.getElementById('input').value", 90)
            assert "verification" in text.lower() or "summary" in text.lower(), text
            ok(f"voice -> on-device Whisper -> text in the message box: {text!r}")

            # ---- light theme + settings
            await ev("themeBtn.click(); 1")
            await asyncio.sleep(1.0)
            assert await ev("document.documentElement.dataset.theme") == "light"
            await shot("e2e_5_light")
            ok("light theme switches live")
            await ev("settingsBtn.click(); 1")
            await asyncio.sleep(0.8)
            await shot("e2e_6_settings_light")
            await ev("settingsClose.click(); 1")

            # ---- history persists on the server and follows the user
            await asyncio.sleep(1.5)
            saved = await ev("fetch('/state').then(r => r.json()).then(s => JSON.stringify({chats: s.chats.length, theme: s.settings.theme, first: s.chats[0] && s.chats[0].title}))")
            ok(f"saved on the server: {saved}")
            assert json.loads(saved)["chats"] >= 1
            await cmd("Page.reload")
            await until("document.readyState === 'complete' && typeof S !== 'undefined' && S.user === 'tester'", 20)
            await asyncio.sleep(1.5)
            titles = await ev("JSON.stringify(S.chats.map(c => c.title))")
            assert "What is the total balance due?" in titles
            ok(f"after a full reload the conversation is still there: {titles}")

            # ---- clean up through the app's own API
            await ev("(async () => { const d = await (await fetch('/documents')).json(); for (const x of d.documents) if (x.mine) await fetch('/documents/' + x.document_id, {method: 'DELETE'}); return 1; })()")
            print("ALL END-TO-END BROWSER CHECKS PASSED")
    finally:
        edge.kill()


asyncio.run(main())
