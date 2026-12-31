"""Tiny headless-Chrome driver over CDP. Needs `websocket-client` and Chrome."""
import json, os, shutil, subprocess, tempfile, time, urllib.request
import websocket


class Chrome:
    def __init__(self, width=1280, height=800, chrome=None):
        chrome = chrome or shutil.which("google-chrome") or shutil.which("chromium")
        self.dir = tempfile.mkdtemp(prefix="pp-chrome-")
        self.proc = subprocess.Popen(
            [chrome, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.dir}",
             f"--window-size={width},{height}", "--no-first-run", "--disable-background-timer-throttling",
             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        portfile = os.path.join(self.dir, "DevToolsActivePort")
        for _ in range(100):
            if os.path.exists(portfile) and open(portfile).read().count("\n"):
                break
            time.sleep(0.1)
        port = open(portfile).read().split()[0]
        pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
        url = next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"]
        self.ws = websocket.create_connection(url, timeout=3600, suppress_origin=True)
        self.n = 0
        self.events = []
        for domain in ("Page", "Runtime", "Log", "Network"):
            self.call(domain + ".enable")

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]
            self.events.append(msg)

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description"))
        return r["result"].get("value")

    def close(self):
        self.proc.terminate()
        self.proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)
