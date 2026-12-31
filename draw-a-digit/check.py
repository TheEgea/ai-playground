"""Check index.html in headless Chrome, through the DevTools protocol.

    python check.py [--shots DIR]

Needs numpy, websocket-client, Google Chrome/Chromium and the data/ folder
that train.py downloads.
"""
import argparse
import base64
import json
import pathlib
import shutil
import subprocess
import tempfile
import time
import urllib.request

import numpy as np
import websocket

from train import load, preprocess

ROOT = pathlib.Path(__file__).resolve().parent


# ---------- Python reference, rebuilt from what is inside the page ----------
def page_weights():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    model = json.loads(html.split('<script id="model" type="application/json">')[1].split("</script>")[0])
    nets = []
    for snap in model["snapshots"]:
        nets.append([])
        for layer, a, b in zip(snap["layers"], model["sizes"][:-1], model["sizes"][1:]):
            W = np.frombuffer(base64.b64decode(layer["w"]), np.int8).reshape(a, b) * layer["s"]
            nets[-1].append((W, np.frombuffer(base64.b64decode(layer["b"]), "<f4").astype(np.float64)))
    return model, nets


def probabilities(net, X):
    for i, (W, b) in enumerate(net):
        X = X @ W + b
        if i < len(net) - 1:
            X = np.tanh(X)
    e = np.exp(X - X.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# ---------- synthetic handwriting ----------
def arc(cx, cy, rx, ry, a, b, n=20):
    t = np.radians(np.linspace(a, b, n))
    return [(cx + rx * np.cos(v), cy + ry * np.sin(v)) for v in t]


# Skeletons in a unit box (y downwards), several ways of writing each digit.
DIGITS = {
    0: [[arc(.5, .5, .30, .42, -90, 270)], [arc(.5, .5, .36, .42, -60, -420)]],
    1: [[[(.5, .08), (.5, .92)]], [[(.32, .28), (.55, .08), (.55, .92)]]],
    2: [[arc(.5, .30, .28, .22, -170, 30) + [(.20, .90), (.82, .90)]],
        [arc(.5, .28, .26, .20, -180, 45) + [(.22, .88), (.35, .84), (.50, .90), (.80, .90)]]],
    3: [[arc(.48, .29, .24, .21, -150, 90) + arc(.48, .71, .27, .21, -90, 150)],
        [[(.22, .10), (.74, .10), (.45, .42)] + arc(.47, .67, .27, .24, -90, 150)]],
    4: [[[(.62, .08), (.18, .66), (.86, .66)], [(.64, .35), (.64, .94)]],
        [[(.30, .08), (.24, .55), (.80, .55)], [(.68, .12), (.68, .92)]]],
    5: [[[(.74, .10), (.30, .10), (.27, .47)] + arc(.48, .66, .28, .25, -135, 145)],
        [[(.30, .10), (.27, .46)] + arc(.48, .67, .26, .24, -135, 150), [(.30, .10), (.75, .10)]]],
    6: [[[(.68, .08), (.46, .24), (.30, .46), (.24, .68)] + arc(.50, .70, .26, .22, 180, -170)],
        [arc(.62, .50, .38, .42, -100, -180) + arc(.48, .70, .24, .21, 180, -180)]],
    7: [[[(.18, .12), (.82, .12), (.42, .92)]],
        [[(.18, .12), (.82, .12), (.45, .92)], [(.34, .52), (.72, .52)]],
        [[(.20, .28), (.20, .12), (.80, .12), (.50, .92)]]],
    8: [[arc(.5, .29, .23, .21, 90, 450) + arc(.5, .71, .27, .21, -90, -450)]],
    9: [[arc(.48, .32, .25, .23, 0, 360) + [(.73, .32), (.70, .92)]],
        [arc(.50, .31, .24, .22, -10, -370) + [(.74, .30), (.72, .62), (.62, .86), (.38, .92)]]],
}


def handwrite(digit, rng):
    """One random rendition: affine distortion, slow wobble and point noise."""
    strokes = DIGITS[digit][rng.integers(len(DIGITS[digit]))]
    angle, shear = rng.uniform(-.17, .17), rng.uniform(-.2, .2)
    scale = rng.uniform(.3, .85) * np.array([rng.uniform(.75, 1.2), 1])
    centre = rng.uniform(.4, .6, 2)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ np.array([[1, -shear], [0, 1]])
    phase = rng.uniform(0, 7, 4)
    out = []
    for s in strokes:
        s = np.array(s, float)
        dense = [s[:1]]
        for a, b in zip(s[:-1], s[1:]):
            n = max(2, int(np.linalg.norm(b - a) / .03))
            dense.append(a + (b - a) * np.linspace(0, 1, n)[1:, None])
        p = np.concatenate(dense) - .5
        p += .018 * np.stack([np.sin(p[:, 1] * 9 + phase[0]) + np.sin(p[:, 0] * 13 + phase[1]),
                              np.sin(p[:, 0] * 9 + phase[2]) + np.sin(p[:, 1] * 13 + phase[3])], 1)
        p += rng.normal(0, .005, p.shape)
        out.append((p @ R.T * scale + centre).round(4).tolist())
    return out


def shapes(chrome):
    """Recognition of the European 1 (by flag length and base) and of the 7."""
    def read(digit, skeleton, n=500):
        rng = np.random.default_rng(2)
        saved = DIGITS[digit]
        DIGITS[digit] = [skeleton]
        cases = [handwrite(digit, rng) for _ in range(n)]
        DIGITS[digit] = saved
        got = chrome.js(f"{json.dumps(cases)}.map(s => {{ const p = digit.forward(digit.preprocess(s)).p;"
                        " return p.indexOf(Math.max(...p)) })")
        return np.mean(np.array(got) == digit)

    for base in (False, True):
        row = []
        for share in (.12, .21, .31, .54):  # flag length / digit height, at 45 degrees
            k = share * .84 / 2 ** .5
            one = [[(.55 - k, .08 + k), (.55, .08), (.55, .92)]]
            if base:
                one.append([(.36, .92), (.74, .92)])
            row.append(f"{share:.0%}: {read(1, one):.1%}")
        print(f"1 with flag, {'with' if base else 'no'} base -> " + ", ".join(row))
    for name, group in (("no bar", [DIGITS[7][0], DIGITS[7][2]]), ("crossed", [DIGITS[7][1]])):
        print(f"7 {name}: " + ", ".join(f"{read(7, seven):.1%}" for seven in group))


# ---------- DevTools ----------
class Chrome:
    def __init__(self):
        exe = shutil.which("google-chrome") or shutil.which("chromium")
        self.profile = tempfile.mkdtemp()
        self.proc = subprocess.Popen(
            [exe, "--headless=new", "--remote-debugging-port=0", "--remote-allow-origins=*",
             "--no-first-run", f"--user-data-dir={self.profile}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        portfile = pathlib.Path(self.profile, "DevToolsActivePort")
        for _ in range(100):
            if portfile.exists() and portfile.read_text():
                break
            time.sleep(.1)
        port = portfile.read_text().split()[0]
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
        url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        self.ws = websocket.create_connection(url, timeout=120)
        self.id, self.events = 0, []

    def call(self, method, **params):
        self.id += 1
        self.ws.send(json.dumps({"id": self.id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]
            self.events.append(msg)

    def js(self, expression):
        r = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def open(self, width, height, mobile=False, dark=False):
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=2 if mobile else 1, mobile=mobile)
        self.call("Emulation.setTouchEmulationEnabled", enabled=mobile)
        self.call("Emulation.setEmulatedMedia",
                  features=[{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}])
        self.call("Page.navigate", url=(ROOT / "index.html").as_uri())
        time.sleep(2.5)

    def draw(self, strokes, touch=False):
        """Draw with real input events on the pad."""
        self.js("document.getElementById('clear').click(); scrollTo(0,0)")
        x, y, w = self.js("(()=>{const p=document.getElementById('pad'),r=p.getBoundingClientRect();"
                          "return [r.left+p.clientLeft, r.top+p.clientTop, p.clientWidth]})()")
        for stroke in strokes:
            pts = [(x + px * w, y + py * w) for px, py in stroke]
            if touch:
                send = lambda kind, p: self.call("Input.dispatchTouchEvent", type=kind,
                                                 touchPoints=[{"x": p[0], "y": p[1]}] if p else [])
                send("touchStart", pts[0])
                for p in pts[1:]:
                    send("touchMove", p)
                send("touchEnd", None)
            else:
                send = lambda kind, p: self.call("Input.dispatchMouseEvent", type=kind, x=p[0], y=p[1],
                                                 button="left", buttons=1, clickCount=1)
                send("mousePressed", pts[0])
                for p in pts[1:]:
                    send("mouseMoved", p)
                send("mouseReleased", pts[-1])
        time.sleep(1.1)
        return self.js("[digit.result && digit.result.p, digit.strokes.length, scrollY]")

    def shot(self, path, full=True):
        r = self.call("Page.captureScreenshot", captureBeyondViewport=full)
        pathlib.Path(path).write_bytes(base64.b64decode(r["data"]))

    def close(self):
        self.proc.terminate()
        self.proc.wait()
        shutil.rmtree(self.profile, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", help="folder for screenshots")
    args = parser.parse_args()
    model, nets = page_weights()
    _, _, Xte, yte = load()
    Xte = Xte.astype(np.float64)

    chrome = Chrome()
    try:
        for domain in ("Page", "Runtime", "Network", "Log"):
            chrome.call(domain + ".enable")
        chrome.open(1280, 900)

        # 1. JavaScript forward pass against NumPy, all 10,000 test digits.
        data = base64.b64encode((Xte * 255).round().astype(np.uint8).tobytes()).decode()
        chrome.js(f"window.test = Uint8Array.from(atob('{data}'), c => c.charCodeAt(0)); 1")
        probs = np.array(chrome.js(
            "Array.from({length:10000}, (_,i) => digit.forward(Float64Array.from("
            "test.subarray(i*784, i*784+784), v => v/255)).p)"))
        reference = probabilities(nets[-1], Xte)
        print(f"forward JS vs Python, 10000 images: max |dp| = {np.abs(probs - reference).max():.1e}, "
              f"different answers = {(probs.argmax(1) != reference.argmax(1)).sum()}")
        print(f"test accuracy measured in JS: {np.mean(probs.argmax(1) == yte):.2%}")
        worst = 0
        for k, net in enumerate(nets):
            ours = np.array(chrome.js(
                "Array.from({length:200}, (_,i) => digit.forward(Float64Array.from("
                f"test.subarray(i*784, i*784+784), v => v/255), {k}).p)"))
            worst = max(worst, np.abs(ours - probabilities(net, Xte[:200])).max())
        print(f"forward, all {len(nets)} snapshots on 200 images: max |dp| = {worst:.1e}")

        # 2. Input gradient (the "which pixels matter" map) against finite differences.
        x = Xte[0]
        g = np.array(chrome.js("Array.from(digit.inputGradient(digit.forward(Float64Array.from("
                               "test.subarray(0,784), v => v/255)).acts, 7, 2))"))
        logp = lambda X: np.log(probabilities(nets[-1], X))
        pix = np.argsort(-np.abs(g))[:50]
        h = 1e-5
        plus, minus = np.repeat(x[None], 50, 0), np.repeat(x[None], 50, 0)
        plus[np.arange(50), pix] += h
        minus[np.arange(50), pix] -= h
        numeric = ((logp(plus)[:, 7] - logp(plus)[:, 2]) - (logp(minus)[:, 7] - logp(minus)[:, 2])) / (2 * h)
        print(f"input gradient vs finite differences (50 pixels): max relative error = "
              f"{np.max(np.abs(numeric - g[pix]) / np.abs(g[pix])):.1e}")

        # 3. Synthetic handwriting through the page's own preprocessing.
        rng = np.random.default_rng(7)
        cases = [(d, handwrite(d, rng)) for d in range(10) for _ in range(100)]
        chrome.js(f"window.cases = {json.dumps([s for _, s in cases])}; 1")
        out = chrome.js("cases.map(s => { const x = digit.preprocess(s); let m=0,cx=0,cy=0;"
                        "x.forEach((v,i)=>{m+=v; cx+=v*(i%28); cy+=v*(i/28|0)});"
                        "return [digit.forward(x).p, m, cx/m, cy/m] })")
        pred = np.array([o[0] for o in out]).argmax(1)
        truth = np.array([d for d, _ in cases])
        print(f"synthetic strokes: {np.mean(pred == truth):.1%} of {len(cases)} correct; per digit "
              + " ".join(f"{d}:{np.mean(pred[truth == d] == d):.0%}" for d in range(10)))
        print(f"preprocessed ink mass {np.mean([o[1] for o in out]):.0f} (MNIST {Xte.sum(1).mean():.0f}), "
              f"centre of mass {np.mean([o[2] for o in out]):.2f}, {np.mean([o[3] for o in out]):.2f} (MNIST 14, 14)")

        twin = np.array(chrome.js("cases.slice(0,200).map(s => Array.from(digit.preprocess(s)))"))
        ref = np.array([preprocess([np.array(s) for s in c]).ravel() for _, c in cases[:200]])
        print(f"preprocessing JS vs Python, 200 drawings: max pixel difference = {np.abs(twin - ref).max():.1e}")

        # 4. Real input events: mouse on desktop, finger on a phone.
        for label, size, touch in (("mouse", (1280, 900), False), ("touch", (390, 844), True)):
            chrome.open(*size, mobile=touch)
            rng = np.random.default_rng(11)
            hits, moved = [], 0
            for d in range(10):
                strokes = handwrite(d, rng)
                p, count, scroll = chrome.draw(strokes, touch)
                hits.append(int(np.argmax(p)) == d and count == len(strokes))
                moved = max(moved, scroll)
            print(f"{label} events: {sum(hits)}/10 correct, page scrolled while drawing: {moved}px")

        # 5. Layout, languages, themes, and screenshots.
        for name, size, mobile, dark, lang in (
                ("desktop-light-en", (1280, 900), False, False, "en"),
                ("desktop-dark-es", (1280, 900), False, True, "es"),
                ("tablet-light-es", (768, 1000), False, False, "es"),
                ("phone-dark-en", (390, 844), True, True, "en"),
                ("phone-light-es", (360, 740), True, False, "es")):
            chrome.open(*size, mobile=mobile, dark=dark)
            chrome.js(f"localStorage.clear(); document.getElementById('{lang}').click(); 1")
            want = "dark" if dark else "light"
            chrome.js(f"if (document.documentElement.dataset.theme !== '{want}') document.getElementById('theme').click(); 1")
            chrome.draw(handwrite(3, np.random.default_rng(3)))
            chrome.js("document.getElementById('net').scrollIntoView()")
            time.sleep(.3)
            info = chrome.js("[document.documentElement.scrollWidth - innerWidth, document.documentElement.lang,"
                             " document.getElementById('say').textContent]")
            print(f"{name}: horizontal overflow {info[0]}px, lang={info[1]}, \"{info[2]}\"")
            chrome.js("scrollTo(0,0)")
            if args.shots:
                chrome.shot(pathlib.Path(args.shots, name + ".png"))
        chrome.js("localStorage.clear()")

        # 6. Controls.
        chrome.open(1280, 900)
        print("example on load:", chrome.js("digit.result.p.indexOf(Math.max(...digit.result.p))"), "(drawn: 3)")
        chrome.draw(handwrite(4, np.random.default_rng(1)))
        chrome.js("undo.click()")
        time.sleep(.3)
        after_undo = chrome.js("digit.strokes.length")
        chrome.js("clear.click()")
        time.sleep(.3)
        print(f"undo leaves {after_undo} stroke(s); clear -> result {chrome.js('digit.result')}, "
              f"guess '{chrome.js('guess.textContent')}'")
        chrome.js("play.click()")
        time.sleep(7)
        print("play reaches:", chrome.js("stageText.textContent"))

        # 7. "Fool the network": real clicks on the tab, the target and the three methods.
        chrome.open(1280, 900)
        chrome.draw(handwrite(3, np.random.default_rng(3)))

        def click(selector, at=.5):
            x, y = chrome.js(f"(()=>{{const e=document.querySelector('{selector}'); e.scrollIntoView({{block:'center'}});"
                             f"const r=e.getBoundingClientRect(); return [r.x+r.width*{at}, r.y+r.height*{at}]}})()")
            for kind in ("mousePressed", "mouseReleased"):
                chrome.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
            time.sleep(.3)

        click("#tabFool")
        click("#targets button:nth-child(9)")
        for method in ("few", "noise", "hand"):
            click(f"[data-m={method}]")
            if method == "hand":
                click("#adv", .1)  # a blank corner, so one pixel must change
            got = chrome.js("({...adv.dataset})")
            print(f"fool the network, {method}: target {got['goal']}, reads {got['says']}, {got['changed']} pixels changed")

        # 8. The shapes where 1 and 7 get close.
        chrome.open(1280, 900)
        shapes(chrome)

        problems = [e for e in chrome.events if e.get("method") in ("Runtime.exceptionThrown", "Log.entryAdded")]
        urls = {e["params"]["request"]["url"].split(":")[0] for e in chrome.events
                if e.get("method") == "Network.requestWillBeSent"}
        print(f"console errors: {len(problems)} {problems[:3]}")
        print(f"request schemes seen: {sorted(urls)}")
    finally:
        chrome.close()


if __name__ == "__main__":
    main()
