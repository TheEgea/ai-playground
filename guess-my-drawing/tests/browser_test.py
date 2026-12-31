"""Drive index.html in headless Chrome over CDP. Needs websocket-client and Chrome or Chromium.

    python tests/browser_test.py [--shots DIR]

1. JS/Python parity on tests/reference.json (pixels and logits).
2. Replays test drawings the net never trained on with real mouse and touch events.
3. Plays a challenge game, checks languages, themes, mobile layout, no network, no errors.
"""
import argparse, base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parent.parent


def find_chrome():
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        path = Path(os.environ.get(var, "")) / "Google/Chrome/Application/chrome.exe"
        if path.is_file():
            return str(path)
    raise SystemExit("Chrome or Chromium not found")


class Chrome:
    def __init__(self):
        self.profile = tempfile.mkdtemp(prefix="gmd-chrome-")
        self.proc = subprocess.Popen(
            [find_chrome(), "--headless=new", "--remote-debugging-port=0",
             f"--user-data-dir={self.profile}", "--no-first-run", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        port_file = Path(self.profile) / "DevToolsActivePort"
        while True:
            try:  # on Windows the file can still be locked while Chrome writes it
                if port_file.read_text().strip():
                    break
            except OSError:
                pass
            time.sleep(0.1)
        port = port_file.read_text().split()[0]
        pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
        url = next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"]
        self.ws = websocket.create_connection(url, suppress_origin=True, timeout=300)
        self.n, self.requests, self.errors = 0, [], []
        for domain in ("Page", "Runtime", "Network", "Log"):
            self.call(f"{domain}.enable")

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]
            p = m.get("params", {})
            if m.get("method") == "Network.requestWillBeSent":
                self.requests.append(p["request"]["url"])
            elif m.get("method") == "Runtime.exceptionThrown":
                self.errors.append(p["exceptionDetails"])
            elif m.get("method") == "Log.entryAdded" and p["entry"]["level"] == "error":
                self.errors.append(p["entry"]["text"])

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def wait(self, expr, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            if self.js(expr):
                return True
            time.sleep(0.05)
        return False

    def open(self, w, h, mobile=False, scheme="light"):
        self.call("Emulation.setDeviceMetricsOverride", width=w, height=h, mobile=mobile,
                  deviceScaleFactor=3 if mobile else 1)
        self.call("Emulation.setTouchEmulationEnabled", enabled=mobile)
        self.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": scheme}])
        self.call("Page.navigate", url=(ROOT / "index.html").as_uri())
        time.sleep(0.3)
        assert self.wait("document.readyState === 'complete' && !!document.querySelector('#act')")

    def click(self, selector):
        self.js(f"document.querySelector({selector!r}).click()")

    def draw(self, strokes, touch=False, stop_when=None):
        """Replay dataset strokes (0..255) on the board with trusted input events."""
        self.js("document.querySelector('#pad').scrollIntoView({block:'center'})")
        r = self.js("(()=>{const r=pad.getBoundingClientRect();return [r.left,r.top,r.width]})()")
        at = lambda p: (r[0] + r[2] * (0.08 + 0.84 * p[0] / 255), r[1] + r[2] * (0.08 + 0.84 * p[1] / 255))

        def send(kind, p):
            x, y = at(p)
            if touch:
                t = {"down": "touchStart", "move": "touchMove", "up": "touchEnd"}[kind]
                self.call("Input.dispatchTouchEvent", type=t, touchPoints=[] if kind == "up" else [{"x": x, "y": y}])
            else:
                t = {"down": "mousePressed", "move": "mouseMoved", "up": "mouseReleased"}[kind]
                self.call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", buttons=0 if kind == "up" else 1,
                          clickCount=1)

        for s in strokes:
            send("down", s[0])
            for a, b in zip(s, s[1:]):
                for k in (1, 2, 3):
                    send("move", [a[0] + (b[0] - a[0]) * k / 3, a[1] + (b[1] - a[1]) * k / 3])
            send("up", s[-1])
            if stop_when and self.js(stop_when):
                return

    def settle(self):
        assert self.wait("!busy && sent === version")

    def shot(self, path):
        data = self.call("Page.captureScreenshot", format="png")["data"]
        Path(path).write_bytes(base64.b64decode(data))

    def close(self):
        self.proc.terminate()
        self.proc.wait(15)
        shutil.rmtree(self.profile, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path)
    shots = ap.parse_args().shots
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    held = json.loads((ROOT / "tests" / "heldout.json").read_text(encoding="utf-8"))
    ref = json.loads((ROOT / "tests" / "reference.json").read_text())
    c = Chrome()
    shot = lambda n: shots and c.shot(shots / f"{n}.png")
    try:
        c.open(1100, 900)

        # 1. parity
        c.js(f"window.REF = {json.dumps(ref)}; 1")
        res = c.js("""(()=>{let px=0,lg=0,agree=0;for(const r of REF){const img=net.rasterize(r.strokes),z=net.forward(img);
            r.pixels.forEach((v,i)=>px=Math.max(px,Math.abs(v-img[i])));r.logits.forEach((v,i)=>lg=Math.max(lg,Math.abs(v-z[i])));
            const am=a=>a.indexOf(Math.max(...a));agree+=am([...z])===am(r.logits)}return {n:REF.length,px,lg,agree}})()""")
        print(f"parity: {res['n']} drawings, max pixel diff {res['px']:.2e}, max logit diff {res['lg']:.2e}, "
              f"same top-1 {res['agree']}/{res['n']}")
        assert res["px"] < 1e-3 and res["lg"] < 1e-2 and res["agree"] == res["n"]

        # The whole held-out set through the JS net, without input events.
        c.js(f"window.HELD = {json.dumps(held)}; 1")
        res = c.js("""(()=>{let ok=0,same=0;const t0=performance.now();for(const d of HELD){const z=net.forward(net.rasterize(d.strokes));
            const k=z.indexOf(Math.max(...z));ok+=k===d.label;same+=k===d.python}
            return {n:HELD.length,ok,same,ms:(performance.now()-t0)/HELD.length}})()""")
        print(f"held-out in JS: top-1 {res['ok']}/{res['n']}, same answer as Python {res['same']}/{res['n']}, "
              f"{res['ms']:.1f} ms per inference")

        # 2. real input events, free mode
        c.click("[data-mode=free]")
        for label, touch, size in (("mouse", False, (1100, 900, False)), ("touch", True, (390, 844, True))):
            c.open(*size)
            c.click("[data-mode=free]")
            sample = held[::10]  # one per class
            top1 = top3 = 0
            for d in sample:
                c.click("#clear")
                c.draw(d["strokes"], touch=touch)
                c.settle()
                best = c.js("probs ? [...probs.keys()].sort((a,b)=>probs[b]-probs[a]).slice(0,3) : []")
                top1 += best[:1] == [d["label"]]
                top3 += d["label"] in best
            print(f"{label} drawing: top-1 {top1}/{len(sample)}, top-3 {top3}/{len(sample)}, "
                  f"last inference {float(c.js('document.querySelector(\"#ms\").dataset.ms')):.0f} ms")
            assert top1 >= 0.7 * len(sample)
            assert c.js("scrollX === 0 && document.documentElement.scrollWidth <= innerWidth"), "horizontal overflow"

        # A small drawing in a corner must still fill the network's 48x48 input, as in training.
        c.open(1100, 900)
        c.click("[data-mode=free]")
        d = held[0]
        c.draw([[[v * 0.3 for v in p] for p in s] for s in d["strokes"]])
        c.settle()
        span = c.js("""(()=>{const a=$('seen').getContext('2d').getImageData(0,0,48,48).data;let x0=48,y0=48,x1=0,y1=0;
            for(let y=0;y<48;y++)for(let x=0;x<48;x++)if(a[(y*48+x)*4]>40){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
            return Math.max(x1-x0,y1-y0)+1})()""")
        print(f"small drawing spans {span} of 48 pixels in the network input")
        assert span >= 38, "the drawing is not fitted to the network input"

        # 3. challenge game
        for name, size, scheme, touch in (("desktop-light", (1100, 900, False), "light", False),
                                          ("mobile-dark", (390, 844, True), "dark", True)):
            c.open(*size, scheme=scheme)
            c.js("localStorage.clear(); 1")
            c.open(*size, scheme=scheme)
            assert c.js("document.documentElement.lang") == "en", "English must be the default"
            assert c.js("document.documentElement.dataset.theme") == scheme
            shot(f"{name}-0-start")
            c.click("#act")
            wins = 0
            for i in range(6):
                shot(f"{name}-1-ready") if i == 0 else None
                c.click("#act")  # Go!
                word = c.js("words[round]")
                d = next(d for d in held if d["label"] == word and d["python"] == word)
                c.draw(d["strokes"], touch=touch, stop_when="phase !== 'play'")
                c.wait("phase !== 'play'", 3) if i < 5 else None
                if c.js("phase") == "play":
                    c.settle()
                    shot(f"{name}-2-playing")
                    c.click("#skip")
                wins += c.js("results[results.length-1].ok")
                if i == 0:
                    time.sleep(1.2)
                    shot(f"{name}-3-done")
                c.click("#act")
            assert c.js("phase") == "final"
            print(f"{name} game: {wins}/6 words guessed, score {c.js('score')}")
            time.sleep(0.3)
            shot(f"{name}-4-final")

            # a half-finished drawing, to look at the live read-outs
            c.click("[data-mode=free]")
            c.draw(held[0]["strokes"], touch=touch)
            c.settle()
            shot(f"{name}-5-free")
            c.click("#lang")
            assert c.js("document.documentElement.lang") == "es"
            assert "Dibuja" in c.js("document.querySelector('#word').textContent")
            shot(f"{name}-6-es")
            c.click("#undo")
            c.click("#theme")
            assert c.js("document.documentElement.dataset.theme") != scheme

        # timer expiry
        c.open(1100, 900)
        c.click("#act")
        c.click("#act")
        c.js("deadline = performance.now() + 300; 1")
        assert c.wait("phase === 'done' && outcome.kind === 'timeout'", 5)
        print("timeout: ok")

        external = [u for u in c.requests if not u.startswith(("file:", "data:", "blob:"))]
        assert c.js("!!worker"), "worker did not start"
        assert not external, external
        assert not c.errors, c.errors
        print(f"external requests: 0, page errors: 0, worker: running")
    finally:
        c.close()


if __name__ == "__main__":
    main()
