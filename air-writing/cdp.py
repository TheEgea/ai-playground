"""Small Chrome DevTools Protocol client for the checks (needs websocket-client)."""
import base64
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
import urllib.request

import websocket

WINDOWS = [pathlib.Path(os.environ.get(v, "")) / "Google/Chrome/Application/chrome.exe"
           for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]


def find_chrome():
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    for path in WINDOWS:
        if path.is_file():
            return str(path)
    raise SystemExit("Chrome or Chromium not found")


class Chrome:
    def __init__(self, *flags, size=(1280, 900)):
        self.profile = tempfile.mkdtemp()
        self.proc = subprocess.Popen(
            [find_chrome(), "--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--remote-debugging-port=0", f"--user-data-dir={self.profile}",
             "--no-first-run", "--hide-scrollbars", f"--window-size={size[0]},{size[1]}", *flags, "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        portfile = pathlib.Path(self.profile, "DevToolsActivePort")
        for _ in range(300):
            try:  # on Windows the file can still be locked while Chrome writes it
                if len(portfile.read_text().split()) > 1:
                    break
            except OSError:
                pass
            time.sleep(.1)
        port = portfile.read_text().split()[0]
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
        url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        self.ws = websocket.create_connection(url, timeout=180, suppress_origin=True)
        self.n, self.requests, self.errors = 0, [], []
        for domain in ("Page", "Runtime", "Network", "Log"):
            self.cmd(domain + ".enable")

    def cmd(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]
            m, p = msg.get("method"), msg.get("params", {})
            if m == "Network.requestWillBeSent":
                self.requests.append(p["request"]["url"])
            elif m == "Runtime.exceptionThrown":
                self.errors.append(p["exceptionDetails"].get("exception", {}).get("description", "exception"))
            elif m == "Log.entryAdded" and p["entry"]["level"] == "error":
                self.errors.append(p["entry"]["text"])

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"]["exception"]["description"])
        return r["result"].get("value")

    def wait(self, expr, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            if self.js(expr):
                return True
            time.sleep(.1)
        return False

    def open(self, url):
        self.cmd("Page.navigate", url=url)
        time.sleep(.3)
        self.wait("document.readyState === 'complete'")
        time.sleep(.3)

    def size(self, width, height):
        self.cmd("Emulation.setDeviceMetricsOverride", width=width, height=height,
                 deviceScaleFactor=1, mobile=width < 500)

    def box(self, selector):
        """[left, top, width, height] of an element, after scrolling it into view."""
        return self.js(f"""(() => {{ const e = document.querySelector({json.dumps(selector)});
            e.scrollIntoView({{block: 'center', behavior: 'instant'}});
            const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }})()""")

    def click(self, selector):
        """A real click at the element's centre; fails if something covers it or it is disabled."""
        x, y, w, h = self.box(selector)
        x, y = x + w / 2, y + h / 2
        if not self.js(f"""(() => {{ const e = document.querySelector({json.dumps(selector)});
                return !e.disabled && e.contains(document.elementFromPoint({x}, {y})); }})()"""):
            raise AssertionError(f"not clickable: {selector}")
        for kind in ("mousePressed", "mouseReleased"):
            self.cmd("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    def stroke(self, selector, points, touch=False):
        """Drag through points given as fractions (0..1) of the element."""
        x0, y0, w, h = self.box(selector)
        xy = [(x0 + x * w, y0 + y * h) for x, y in points]
        for i, (x, y) in enumerate(xy):
            if touch:
                self.cmd("Input.dispatchTouchEvent", type="touchMove" if i else "touchStart",
                         touchPoints=[{"x": x, "y": y}])
            else:
                self.cmd("Input.dispatchMouseEvent", type="mouseMoved" if i else "mousePressed", x=x, y=y,
                         button="left", buttons=1, clickCount=1)
        if touch:
            self.cmd("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
        else:
            self.cmd("Input.dispatchMouseEvent", type="mouseReleased", x=xy[-1][0], y=xy[-1][1],
                     button="left", clickCount=1)

    def shot(self, path):
        data = self.cmd("Page.captureScreenshot", captureBeyondViewport=True)["data"]
        pathlib.Path(path).write_bytes(base64.b64decode(data))

    def external(self, *allowed):
        return [u for u in self.requests if not u.startswith(("data:", "blob:", "file:", "about:", *allowed))]

    def close(self):
        self.ws.close()
        self.proc.terminate()
        self.proc.wait(15)
        shutil.rmtree(self.profile, ignore_errors=True)
