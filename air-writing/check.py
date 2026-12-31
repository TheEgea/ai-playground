#!/usr/bin/env python3
"""End-to-end checks in headless Chrome over the DevTools protocol (needs websocket-client).

    python3 check.py [--shots DIR]

No real camera is touched: Chrome gets a fake capture device that plays a video
built here from two Wikimedia Commons photographs (downloaded once into
test-media/, which is not committed).
"""
import argparse
import base64
import json
import math
import pathlib
import random
import subprocess
import sys
import time
import urllib.request

from cdp import Chrome

ROOT = pathlib.Path(__file__).resolve().parent
MEDIA = ROOT / "test-media"
SOURCE = ROOT.parent / "draw-a-digit" / "index.html"
PORT = 8765
BASE = f"http://localhost:{PORT}/"
# Wikimedia Commons: an "OK" gesture (CC BY-SA 4.0) and an open hand (CC0).
PHOTOS = {"ok.jpg": "Gebaar_-_Okay.JPG", "open.jpg": "A_hand.jpg"}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


# ---------- test material ----------
def fetch_photos():
    MEDIA.mkdir(exist_ok=True)
    for name, title in PHOTOS.items():
        if not (MEDIA / name).exists():
            url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{title}?width=960"
            req = urllib.request.Request(url, headers={"User-Agent": "demo-test-fetch/1.0"})
            (MEDIA / name).write_bytes(urllib.request.urlopen(req).read())


def path_at(points, u):
    """Point at fraction u of the length of a polyline."""
    steps = [math.dist(a, b) for a, b in zip(points, points[1:])]
    left = u * sum(steps)
    for a, b, d in zip(points, points[1:], steps):
        if left <= d and d:
            return [a[i] + (b[i] - a[i]) * left / d for i in (0, 1)]
        left -= d
    return list(points[-1])


# What the visitor should see (mirrored view), in pixels of a 640x480 frame.
TRACES = {
    7: [(270, 130), (430, 130), (330, 370)],
    2: [(280, 180), (300, 135), (355, 115), (405, 135), (420, 185), (390, 240), (270, 360), (440, 360)],
}
FPS = 30


def make_video(chrome, digit, path):
    """MJPEG: open hand, nothing, pinching hand tracing `digit`, open hand."""
    uris = {n: "data:image/jpeg;base64," + base64.b64encode((MEDIA / n).read_bytes()).decode() for n in PHOTOS}
    chrome.open("about:blank")
    chrome.js(f"""(async () => {{
      const load = src => new Promise(ok => {{ const i = new Image(); i.onload = () => ok(i); i.src = src; }});
      window.P = await load("{uris['ok.jpg']}"); window.O = await load("{uris['open.jpg']}");
      window.c = Object.assign(document.createElement("canvas"), {{width:640, height:480}});
      const g = c.getContext("2d");
      window.bg = "#999";  /* plain grey: the detector finds both hands at every point of the traces */
      window.frame = (kind, x, y) => {{
        g.fillStyle = bg; g.fillRect(0,0,640,480);
        if (kind === "open") g.drawImage(O, 190, 40, 340*O.width/O.height*1.1, 374);
        /* hand and forearm with some background, placed so the pinch (715,285) lands on x,y */
        if (kind === "pinch"){{ const s = .65; g.drawImage(P, 200,0, 700,640, x-515*s, y-285*s, 700*s, 640*s); }}
        return c.toDataURL("image/jpeg", .85).split(",")[1];
      }};
    }})()""")
    raw = lambda p: (640 - p[0], p[1])
    trace = TRACES[digit]
    plan = [("open", 0, 0)] * (2 * FPS) + [("none", 0, 0)] * (FPS // 2)
    plan += [("pinch", *raw(trace[0]))] * FPS
    plan += [("pinch", *raw(path_at(trace, i / (5 * FPS)))) for i in range(5 * FPS)]
    plan += [("pinch", *raw(trace[-1]))] * (FPS // 2) + [("open", 0, 0)] * (5 * FPS)
    cache = {}
    with open(path, "wb") as out:
        for kind, x, y in plan:
            key = (kind, round(x), round(y))
            if key not in cache:
                cache[key] = base64.b64decode(chrome.js(f"frame('{key[0]}',{key[1]},{key[2]})"))
            out.write(cache[key])


def synthetic_strokes(rng):
    a, b = rng.uniform(.1, .3), rng.uniform(.1, .3)
    out = []
    for _ in range(rng.randint(1, 3)):
        x, y, s = rng.uniform(.2, .8), rng.uniform(.2, .8), []
        for _ in range(rng.randint(2, 30)):
            x, y = x + rng.uniform(-a, a) / 3, y + rng.uniform(-b, b) / 3
            s.append([round(x, 4), round(y, 4)])
        out.append(s)
    return out


FAKE_HAND = """window.lmk = (x, y, pinched) => {
  const a = air.aspect, p = (dx, dy) => ({x: 1-(x+dx)/a, y: y+dy});
  const lm = Array.from({length:21}, () => p(0,.1));
  lm[0] = p(0,.3); lm[9] = p(0,.1); lm[5] = p(-.07,.12); lm[17] = p(.07,.12);   // palm size .2
  lm[8] = p(0,0); lm[4] = p(pinched === true ? .02 : pinched === false ? .16 : pinched*.2, 0);
  return lm; };
window.T0 = 1e6; window.step = (x, y, pinched) => { T0 += 33; air.hand(x === null ? null : lmk(x, y, pinched), T0); };"""


# ---------- checks ----------
def gestures(c):
    c.js(FAKE_HAND)
    reset = "document.getElementById('clear').click(); T0 += 10000; for (let i=0;i<12;i++) step(null);"
    n = lambda: c.js("air.strokes.length")
    c.js(reset + "for (let i=0;i<20;i++) step(.3+i*.02, .4, false)")
    check("open hand does not draw", n() == 0)
    c.js(reset + "step(.3,.4,true); step(.3,.4,false); step(.3,.4,false)")
    check("one noisy pinched frame does not draw", n() == 0)
    c.js(reset + "for (let i=0;i<20;i++) step(.3+i*.02, .4, true)")
    check("pinch draws one stroke", n() == 1 and c.js("air.pen.down"))
    c.js("step(.7,.4,.4); step(.72,.4,.4)")
    check("hysteresis: half-open fingers keep drawing", c.js("air.pen.down"))
    c.js("step(.9,.9,false); step(.7,.4,true)")
    check("a single open frame does not split the stroke", n() == 1 and c.js("air.pen.down")
          and c.js("Math.max(...air.strokes[0].map(p => p[1])) > .5"))
    before = c.js("air.strokes[0].length")
    c.js("for (let i=0;i<5;i++) step(.2,.2,false)")
    check("release lifts the pen and drops the drift", not c.js("air.pen.down") and c.js("air.strokes[0].length") == before)
    c.js("T0 += 1000; for (let i=0;i<10;i++) step(.5+i*.02,.6,true); for (let i=0;i<5;i++) step(.6,.6,false)")
    check("second pinch soon after adds a stroke", n() == 2)
    c.js("T0 += 4000; for (let i=0;i<10;i++) step(.5,.2+i*.03,true); for (let i=0;i<5;i++) step(.5,.5,false)")
    check("pinch after a pause starts a new digit", n() == 1)
    c.js(reset + "for (let i=0;i<10;i++) step(.5,.5,true); for (let i=0;i<5;i++) step(.5,.5,false)")
    check("a pinch without movement leaves no dot", n() == 0)
    c.js(reset + "for (let i=0;i<10;i++) step(.3+i*.03,.5,true); step(null); step(null)")
    held = c.js("air.pen.down")
    c.js("for (let i=0;i<10;i++) step(null)")
    check("lost hand: short gap tolerated, longer one lifts", held and not c.js("air.pen.down") and n() == 1)
    jitter = c.js(reset + """(() => { let s = 7; const r = () => ((s = s*16807 % 2147483647)/2147483647 - .5)*.012;
      const out = []; for (let i=0;i<60;i++){ step(.5+r(), .5+r(), false); if (i>10) out.push(air.pen.cursor[0]); }
      return Math.max(...out) - Math.min(...out); })()""")
    check("smoothing reduces jitter of a still hand", jitter < .008, f"spread {jitter:.4f} from .012")
    c.js(reset)


def parity(c):
    rng = random.Random(1)
    cases = [synthetic_strokes(rng) for _ in range(200)]
    run = f"{json.dumps(cases)}.map(s => N.forward(N.preprocess(s)).p)"
    mine = c.js(run.replace("N.", "Digit."))
    c.open(SOURCE.as_uri())
    theirs = c.js(run.replace("N.", "digit."))
    worst = max(abs(a - b) for x, y in zip(mine, theirs) for a, b in zip(x, y))
    check("same probabilities as draw-a-digit on 200 drawings", worst < 1e-12, f"max difference {worst:.1e}")


def mouse(c, points, touch=False):
    box = c.js("(r => [r.left, r.top, r.height])(document.getElementById('ink').getBoundingClientRect())")
    xy = [(box[0] + x / 480 * box[2], box[1] + y / 480 * box[2]) for x, y in (path_at(points, i / 60) for i in range(61))]
    for i, (x, y) in enumerate(xy):
        if touch:
            c.cmd("Input.dispatchTouchEvent", type="touchStart" if not i else "touchMove", touchPoints=[{"x": x, "y": y}])
        else:
            c.cmd("Input.dispatchMouseEvent", type="mousePressed" if not i else "mouseMoved", x=x, y=y,
                  button="left", buttons=1, clickCount=1)
    if touch:
        c.cmd("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
    else:
        c.cmd("Input.dispatchMouseEvent", type="mouseReleased", x=xy[-1][0], y=xy[-1][1], button="left", clickCount=1)
    time.sleep(.2)
    return c.js("air.result && air.result.p.indexOf(Math.max(...air.result.p))")


def external(c):
    return [u for u in c.requests if not u.startswith((BASE, "data:", "blob:", "file:", "about:"))]


def page_checks(shots):
    c = Chrome()
    try:
        c.open(BASE)
        check("English by default", c.js("document.documentElement.lang === 'en' && document.title === 'Air writing'"))
        for digit in TRACES:
            got = mouse(c, TRACES[digit])
            check(f"mouse drawing of a {digit}", got == digit, f"read {got}")
            c.js("document.getElementById('clear').click()")
        c.cmd("Emulation.setTouchEmulationEnabled", enabled=True)
        got = mouse(c, TRACES[7], touch=True)
        check("touch drawing of a 7", got == 7, f"read {got}")
        c.js("document.getElementById('undo').click()")
        time.sleep(.2)
        check("undo empties the pad", c.js("air.strokes.length === 0 && !air.result"))
        gestures(c)
        for lang, theme, w, h in (("en", "light", 1280, 900), ("es", "dark", 1280, 900), ("es", "light", 360, 780),
                                  ("en", "dark", 360, 780)):
            c.cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=w < 500)
            c.js(f"localStorage.setItem('air-lang','{lang}'); localStorage.setItem('air-theme','{theme}')")
            c.open(BASE)
            mouse(c, TRACES[2])
            ok = c.js(f"document.documentElement.lang === '{lang}' && document.documentElement.scrollWidth <= innerWidth")
            check(f"{lang} {theme} {w}px: no horizontal scroll", ok)
            if shots:
                c.shot(shots / f"{lang}-{theme}-{w}.png")
        check("no requests to other sites", not external(c), ", ".join(external(c)))
        check("no console errors", not c.errors, " | ".join(c.errors[:3]))
        c.requests.clear()
        c.open((ROOT / "index.html").as_uri())
        got = mouse(c, TRACES[7])
        c.js("document.getElementById('camera').click()")
        check("opened as a file: mouse works, camera explains the server",
              got == 7 and "serve.py" in c.js("document.getElementById('status').textContent"), f"read {got}")
        parity(c)
    finally:
        c.close()


def camera_checks(video, digit, shots):
    c = Chrome("--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
               f"--use-file-for-fake-video-capture={video}")
    try:
        c.open(BASE)
        c.js("document.getElementById('camera').click()")
        check(f"[{digit}] camera and hand tracker start", c.wait("air.state === 'on'", 90),
              c.js("document.getElementById('status').textContent"))
        check(f"[{digit}] the real detector finds the hand", c.wait("air.detections > 10", 30))
        # The video started while the model was loading, and it loops: wait for the
        # gap without a hand, so the whole trace is seen from its start.
        c.wait("!air.pen.cursor", 30)
        c.js("document.getElementById('clear').click()")
        drew = c.wait("air.pen.down", 30)
        check(f"[{digit}] pinch photo puts the pen down", drew)
        time.sleep(3)
        if shots:
            c.shot(shots / f"camera-drawing-{digit}.png")
        check(f"[{digit}] open hand lifts the pen", c.wait("!air.pen.down", 20))
        time.sleep(.5)
        got = c.js("air.result && air.result.p.indexOf(Math.max(...air.result.p))")
        info = c.js("[air.strokes.length, air.frames, air.detections]")
        check(f"[{digit}] digit read from the video", got == digit,
              f"read {got}; strokes {info[0]}, frames {info[1]}, with hand {info[2]}")
        if shots:
            c.shot(shots / f"camera-done-{digit}.png")
        c.js("document.getElementById('camera').click()")
        check(f"[{digit}] stopping releases the camera",
              c.js("air.state === 'off' && document.getElementById('video').srcObject === null"))
        check(f"[{digit}] camera mode: no requests to other sites", not external(c), ", ".join(external(c)))
        errors = [e for e in c.errors if "XNNPACK" not in e]
        check(f"[{digit}] camera mode: no console errors", not errors, " | ".join(errors[:4]))
    finally:
        c.close()


def denied_check():
    c = Chrome("--use-fake-device-for-media-stream", "--deny-permission-prompts")
    try:
        c.open(BASE)
        c.js("document.getElementById('camera').click()")
        ok = c.wait("document.getElementById('status').textContent.includes('denied')", 20)
        check("permission denied: message, and the pad still works", ok and mouse(c, TRACES[7]) == 7,
              c.js("document.getElementById('status').textContent"))
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=pathlib.Path)
    a = ap.parse_args()
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
    fetch_photos()
    server = subprocess.Popen([sys.executable, str(ROOT / "serve.py"), "--port", str(PORT)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(.8)
        page_checks(a.shots)
        denied_check()
        for digit in TRACES:
            video = MEDIA / f"trace-{digit}.mjpeg"
            maker = Chrome()
            try:
                make_video(maker, digit, video)
            finally:
                maker.close()
            camera_checks(video, digit, a.shots)
    finally:
        server.terminate()
    print(f"\n{len(failures)} failure(s)" + (": " + ", ".join(failures) if failures else ""))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
