"""End-to-end checks in headless Chrome: real clicks, mouse and touch strokes.

    pip install websocket-client
    python check.py [--shots DIR]
"""
import argparse
import math
import pathlib
import sys
import time

from cdp import Chrome

PAGE = (pathlib.Path(__file__).resolve().parent / "index.html").as_uri()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def dense(points, n=8):
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            for a, b in zip(points, points[1:]) for i in range(n + 1)]


def shape(kind, j):
    """Hand-made variants of a circle or a cross; j wobbles size and place."""
    dx, dy, s = .03 * math.sin(j * 2.1), .03 * math.cos(j * 1.7), .25 + .02 * (j % 4)
    if kind == "o":
        return [dense([(.5 + dx + s * math.cos(a / 12 * math.tau + j), .5 + dy + s * math.sin(a / 12 * math.tau + j))
                       for a in range(13)], 2)]
    return [dense([(.5 - s + dx, .5 - s), (.5 + s, .5 + s + dy)]),
            dense([(.5 + s, .5 - s + dy), (.5 - s + dx, .5 + s)])]


def status(c):
    return c.js("document.getElementById('status').textContent")


def train(c):
    c.click("#trainBtn")
    return c.wait("statusKey === 'done' || statusKey === 'diverged'", 240) and c.js("statusKey === 'done'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=pathlib.Path)
    a = ap.parse_args()
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
    c = Chrome()
    try:
        c.open(PAGE)
        check("English by default, samples loaded",
              c.js("document.documentElement.lang === 'en' && classes.length === 3 && classes[0].examples.length === 10"))

        t0 = time.time()
        check("train button trains on the samples", train(c), f"{status(c)} in {time.time() - t0:.0f} s")
        score = c.js("[result.hits.filter(([y,p]) => y === p).length, result.hits.length]")
        check("cross-validation score on samples", score[1] == 30 and score[0] >= 27, f"{score[0]} of {score[1]}")
        check("loss curve went down", c.js("history.at(-1).loss < history[0].loss / 2"))
        right = c.js("""PROTOS.slice(0, 3).map((p, i) => { const P = predict(p).P; return P.indexOf(Math.max(...P)) === i; })""")
        check("recognises the three sample shapes", all(right), str(right))
        c.stroke("#tryPad", c.js("PROTOS[2][0]"))
        verdict = c.js("document.getElementById('verdict').textContent")
        check("drawing a house with the mouse", verdict == "House", verdict)
        if a.shots:
            c.shot(a.shots / "trained-en-light.png")
        c.click("#clearTry")
        check("clear empties the verdict", c.js("document.getElementById('verdict').textContent === ''"))

        c.click("#checkBtn")
        c.wait("lastCheck !== null", 240)
        check("gradient check passes", c.js("lastCheck.ok"), c.js("document.getElementById('checkOut').textContent"))
        c.js("lastCheck = null")
        c.click("#sabotage")
        c.click("#checkBtn")
        c.wait("lastCheck !== null", 240)
        check("gradient check catches the planted bug", c.js("!lastCheck.ok"), c.js("lastCheck.rel.toExponential(1)"))

        c.click("#wipe")
        check("start empty disables training", c.js("document.getElementById('trainBtn').disabled"))
        c.click("#auto")  # save with the button, not after a pause
        for k, kind in enumerate("ox"):
            c.click(f"#tabs button:nth-child({k + 1})")
            for j in range(8):
                for s in shape(kind, j):
                    c.stroke("#teachPad", s, touch=k == 1)
                c.click("#addEx")
        n = c.js("classes.map(c => c.examples.length)")
        check("saves drawings made with mouse and touch", n == [8, 8], str(n))
        check("trains on hand-drawn symbols", train(c), status(c))
        for k, kind in enumerate("ox"):
            c.click("#clearTry")
            for s in shape(kind, 11):
                c.stroke("#tryPad", s, touch=True)
            got = c.js("live && live.P.indexOf(Math.max(...live.P))")
            check(f"recognises a new '{kind}'", got == k, f"class {got}")

        c.click("#thumbs canvas")
        check("tapping a thumbnail deletes it and marks the model stale",
              c.js("classes[1].examples.length === 7 && model === null && statusKey === 'stale'"))
        c.click("#addClass")
        check("add symbol", c.js("classes.length === 3 && document.getElementById('trainBtn').disabled"))
        c.click("#delClass")
        check("remove symbol", c.js("classes.length === 2"))
        c.click("#samples5")
        check("five samples", c.js("classes.length === 5 && document.getElementById('addClass').disabled"))
        c.click("#trainBtn")
        time.sleep(.4)
        c.click("#trainBtn")
        check("stop button stops training", c.js("!training && statusKey === 'stopped' && model === null"))
        check("trains five symbols", train(c))
        score = c.js("[result.hits.filter(([y,p]) => y === p).length, result.hits.length]")
        check("five-symbol score", score[0] >= 42, f"{score[0]} of {score[1]}")

        c.click("#langBtn")
        check("Spanish", c.js("document.documentElement.lang === 'es' && document.getElementById('trainBtn').textContent === 'Entrenar la red'"))
        before = c.js("document.documentElement.dataset.theme")
        c.click("#themeBtn")
        check("theme toggles", c.js("document.documentElement.dataset.theme") != before)
        for w, h in ((390, 800), (360, 740)):
            c.size(w, h)
            time.sleep(.5)
            check(f"{w}px: no horizontal scroll", c.js("document.documentElement.scrollWidth <= innerWidth"),
                  c.js("document.documentElement.scrollWidth"))
        if a.shots:
            c.shot(a.shots / "trained-es-dark-360.png")
        check("no external requests", not c.external(), ", ".join(c.external()))
        check("no console errors", not c.errors, " | ".join(c.errors[:3]))
    finally:
        c.close()
    print(f"\n{len(failures)} failure(s)" + (": " + ", ".join(failures) if failures else ""))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
