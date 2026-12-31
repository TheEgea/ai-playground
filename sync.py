#!/usr/bin/env python3
"""Copy the demos from their own folders into this repo and rebuild the front page.

    python3 sync.py                # sources are the folders next to this repo
    python3 sync.py --source DIR   # or somewhere else

Sources are only read. Each demo folder here is a mirror: it is replaced on every run,
so edit the original, not the copy. If the privacy scan finds something, nothing is changed.
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = "https://theegea.github.io/ai-playground/"
REPO = "https://github.com/TheEgea/ai-playground"

SKIP_DIRS = {".git", "data", "datasets", "__pycache__", ".venv", "venv", "env", "node_modules",
             ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints",
             "output", ".claude"}
SKIP_FILES = re.compile(r"(\.pyc|\.log|\.swp|~)$|^\.env|^\.DS_Store$")
TEXT = {".html", ".js", ".mjs", ".css", ".json", ".md", ".py", ".txt", ".ipynb", ".svg", ""}

ALWAYS = {  # what must never be published
    "home path": re.compile(rb"/home/(?!web_user\b)[A-Za-z0-9_.-]+"),  # web_user: Emscripten's fake home
    "Windows path": re.compile(rb"[Cc]:(?:\\\\?|/)Users"),
    "secret": re.compile(rb"\b(?:sk-[A-Za-z0-9_-]{32,}|ghp_[A-Za-z0-9]{36}|github_pat_\w{40,}|"
                         rb"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
EMAIL = re.compile(rb"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# The order here is the order on the front page.
DEMOS = {
    "race-cars": {
        "color": "#d9481c",
        "en": ("Unseen Tracks", "Tiny networks learn to drive by evolution, then take on circuits they have never seen. Draw your own."),
        "es": ("Circuitos nuevos", "Redes diminutas aprenden a conducir por evolución y luego corren circuitos que no han visto. Dibuja el tuyo."),
    },
    "neural-net-from-scratch": {
        "color": "#6d4ad6",
        "en": ("Neural net from scratch", "Forward pass, backpropagation and gradient descent in plain NumPy, with a notebook of challenges (in Spanish)."),
        "es": ("Red neuronal desde cero", "Propagación, retropropagación y descenso de gradiente en NumPy, con un cuaderno de retos."),
    },
    "draw-a-digit": {
        "color": "#1668d6",
        "en": ("Draw a digit", "Write a number, watch every layer of the network decide what it is, then try to fool it."),
        "es": ("Dibuja un dígito", "Escribe un número, mira cómo cada capa de la red decide cuál es y luego intenta engañarla."),
    },
    "predators-and-prey": {
        "color": "#0d7d74",
        "en": ("Predators and prey", "Two species with their own brains evolve to hunt and to get away, live."),
        "es": ("Cazadores y presas", "Dos especies con cerebro propio evolucionan en directo para cazar y para escapar."),
    },
    "learning-to-walk": {
        "color": "#b3366b",
        "en": ("Learning to walk", "2D creatures start by falling over and evolve their way to walking."),
        "es": ("Aprendiendo a andar", "Criaturas 2D que empiezan cayéndose y acaban caminando a base de evolución."),
    },
    "guess-my-drawing": {
        "color": "#a86400",
        "en": ("Guess my drawing", "Doodle against the clock while a network trained on Quick, Draw! guesses what it is."),
        "es": ("Adivina mi dibujo", "Dibuja contrarreloj mientras una red entrenada con Quick, Draw! va adivinando qué es."),
    },
    "train-your-own": {
        "color": "#2e7d32",
        "en": ("Train your own", "Invent a few symbols, draw them, and watch a network written from scratch learn them."),
        "es": ("Entrena la tuya", "Inventa unos símbolos, dibújalos y mira cómo los aprende una red escrita desde cero."),
    },
    "air-writing": {
        "color": "#3f51b5",
        "en": ("Air writing", "Pinch your fingers, write a digit in the air in front of the webcam and a network reads it."),
        "es": ("Escribir en el aire", "Junta los dedos, escribe un dígito en el aire delante de la webcam y una red lo lee."),
    },
}
PAGELESS = {"neural-net-from-scratch"}  # no web page of its own: this script writes one


def present(source, name):
    d = source / name
    return d.is_dir() and ((d / "index.html").is_file() or (name in PAGELESS and (d / "README.md").is_file()))


def ignored_by_git(src, rels):
    if not (src / ".git").exists():
        return set()
    r = subprocess.run(["git", "-C", str(src), "check-ignore", "-z", "--stdin"],
                       input="\0".join(rels), capture_output=True, text=True)
    return set(r.stdout.split("\0"))


def copy_demo(src, dst):
    files = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_symlink() or not p.is_file() or SKIP_DIRS & set(rel.parts[:-1]):
            continue
        if not SKIP_FILES.search(p.name) and p.name != ".gitignore":
            files.append(rel.as_posix())
    ignored = ignored_by_git(src, files)
    for rel in files:
        if rel in ignored:  # what the source keeps out of git is not published either
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)


BACK = ('<a class="pg-back" href="../index.html" title="AI playground" aria-label="Back to all demos" '
        'style="display:inline-flex;align-items:center;justify-content:center;min-height:36px;padding:4px 11px;'
        'margin-right:4px;border:1px solid;border-radius:999px;color:inherit;font:600 14px/1 system-ui,sans-serif;'
        'text-decoration:none;white-space:nowrap;vertical-align:middle;min-width:36px">&#8592;<span>&nbsp;Demos</span></a>'
        '<style>@media (max-width:600px){.pg-back span{display:none}}</style>')


def adapt(dst, name):
    """Small edits on the copy: a back link and links that point to this site."""
    page = dst / "index.html"
    if name not in PAGELESS:
        text = page.read_text(encoding="utf-8")
        # Next to the language button if the page has one, so it sits in the header.
        m = re.search(r'<button[^>]*\bid="(?:lang|langBtn|en)"', text)
        if m:
            text = text[:m.start()] + BACK + text[m.start():]
        else:
            end = text.rfind("</body>")
            end = len(text) if end < 0 else end
            text = text[:end] + f'<p style="text-align:center">{BACK}</p>\n' + text[end:]
        page.write_text(text, encoding="utf-8")
    readme = dst / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        readme.write_text(text.replace(f"https://theegea.github.io/{name}/", f"{SITE}{name}/"), encoding="utf-8")


def scan(root):
    found = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        blob, rel = p.read_bytes(), p.relative_to(root).as_posix()
        checks = dict(ALWAYS)
        if p.suffix in TEXT:  # random bytes in model files look like emails
            checks["email"] = EMAIL
        if "vendor" in p.relative_to(root).parts:
            # Third-party releases, copied unchanged: they carry their authors' emails and build paths.
            checks.pop("home path", None)
            checks.pop("email", None)
        for label, rx in checks.items():
            found += [f"{rel}: {label}: {m.group()[:60].decode(errors='replace')}" for m in rx.finditer(blob)]
        if len(blob) > 100_000_000:
            found.append(f"{rel}: over GitHub's 100 MB limit")
    return found


# ---------------------------------------------------------------- pages

def art(name):
    """One small drawing per demo, in white on the card's colour."""
    s = 'fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"'
    if name == "race-cars":
        road = "M40 120C20 60 70 25 130 45S200 95 245 55S305 40 290 100S210 160 150 140S60 175 40 120Z"
        body = (f'<path d="{road}" {s} stroke-width="30" opacity=".28"/><path d="{road}" {s} stroke-width="2" stroke-dasharray="6 9"/>'
                '<rect x="118" y="36" width="24" height="13" rx="4" fill="#fff" transform="rotate(18 130 42)"/>')
    elif name in ("neural-net-from-scratch", "train-your-own"):
        cols = [(60, [50, 90, 130]), (130, [30, 70, 110, 150]), (200, [30, 70, 110, 150]), (262, [90])]
        body = "".join(f'<path d="M{x} {y}L{x2} {y2}" {s} opacity=".35"/>'
                       for (x, a), (x2, b) in zip(cols, cols[1:]) for y in a for y2 in b)
        body += "".join(f'<circle cx="{x}" cy="{y}" r="9" fill="#fff"/>' for x, a in cols for y in a)
        if name == "train-your-own":
            body += f'<path d="M283 130v34M266 147h34" {s} stroke-width="7"/>'
    elif name == "draw-a-digit":
        rows = ["..####..", ".##..##.", ".....##.", "...###..", ".....##.", ".##..##.", "..####.."]
        body = "".join(f'<rect x="{88 + 18 * x}" y="{27 + 18 * y}" width="16" height="16" rx="3" fill="#fff" '
                       f'opacity="{1 if c == "#" else .14}"/>' for y, r in enumerate(rows) for x, c in enumerate(r))
    elif name == "predators-and-prey":
        prey = [(196, 60, 20), (228, 92, 0), (204, 128, -20), (252, 56, 25), (260, 124, -10), (284, 90, 5)]
        body = "".join(f'<circle cx="{x}" cy="{y}" r="7" fill="#fff" opacity=".75"/>' for x, y, _ in prey)
        body += ('<path d="M150 92L94 70l13 22-13 22Z" fill="#fff"/>'
                 '<path d="M150 92L250 40A112 112 0 0 1 250 144Z" fill="#fff" opacity=".16"/>'
                 f'<path d="M36 92h42M50 74h24M50 110h24" {s} stroke-width="4" opacity=".6"/>')
    elif name == "learning-to-walk":
        body = f'<path d="M20 154H300" {s} stroke-width="3"/>'
        for x, o, legs in ((70, .25, "l-18 34 -4 36M0 0l14 36 -14 34"), (150, .5, "l-6 36 -22 34M0 0l22 32 6 38"),
                           (232, 1, "l22 32 16 38M0 0l-14 36 -26 28")):
            body += (f'<g transform="translate({x} 84)" opacity="{o}"><path d="M0 0l8-48M0 0{legs}" {s} stroke-width="9"/>'
                     '<circle cx="11" cy="-62" r="12" fill="#fff"/></g>')
    elif name == "guess-my-drawing":
        body = (f'<path d="M70 150V90l55-45 55 45v60ZM108 150v-36h34v36" {s} stroke-width="6"/>'
                '<text x="248" y="118" text-anchor="middle" font-size="96" font-weight="800" fill="#fff" font-family="system-ui">?</text>')
    elif name == "air-writing":
        body = (f'<path d="M40 125C70 20 105 30 100 90S125 175 155 100S205 45 195 110S235 150 262 80" {s} stroke-width="8"/>'
                '<circle cx="262" cy="80" r="17" fill="#fff" opacity=".35"/><circle cx="262" cy="80" r="8" fill="#fff"/>')
    return f'<svg viewBox="0 0 320 180" aria-hidden="true">{body}</svg>'


PAGE = """<!doctype html>
<html lang="en">
<head>
<!-- Copyright 2026 Eloi Egea (https://github.com/TheEgea). PolyForm Noncommercial 1.0.0: https://polyformproject.org/licenses/noncommercial/1.0.0 -->
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:">
<title>{title}</title>
<link rel="icon" href="data:,">
<script>try{{var t=localStorage.getItem("pg-theme");if(t)document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>
:root{{--bg:#e9eefb;--card:#fff;--ink:#141b3c;--soft:#4f5a85;--line:#cdd6f0;color-scheme:light}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#0d1230;--card:#171e45;--ink:#f0f2ff;--soft:#a9b2dc;--line:#2c366c;color-scheme:dark}}}}
:root[data-theme=dark]{{--bg:#0d1230;--card:#171e45;--ink:#f0f2ff;--soft:#a9b2dc;--line:#2c366c;color-scheme:dark}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 ui-rounded,"SF Pro Rounded","Avenir Next",Nunito,"Segoe UI",system-ui,sans-serif}}
.wrap{{max-width:1120px;margin:0 auto;padding:20px 20px 56px}}
.tools{{display:flex;justify-content:flex-end;gap:8px}}
button,.btn{{font:inherit;font-size:.9rem;font-weight:700;color:var(--ink);background:var(--card);border:1.5px solid var(--line);border-radius:999px;padding:6px 16px;min-height:40px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center}}
button:hover,.btn:hover{{border-color:var(--ink)}}
button[aria-pressed=true]{{background:var(--ink);color:var(--bg);border-color:var(--ink)}}
:focus-visible{{outline:3px solid #ff9f1c;outline-offset:3px}}
h1{{font-size:clamp(2.8rem,10vw,6.5rem);line-height:.95;letter-spacing:-.045em;font-weight:900;margin:34px 0 14px;text-wrap:balance}}
.lead{{color:var(--soft);font-size:1.15rem;max-width:58ch;margin:0 0 36px}}
.grid{{display:flex;flex-wrap:wrap;gap:22px}}
.card{{flex:1 1 300px;display:flex;flex-direction:column;background:var(--card);border-radius:26px;overflow:hidden;text-decoration:none;color:inherit;border:2px solid transparent}}
.card:first-child{{flex-basis:640px}}
.card:hover{{border-color:var(--c)}}
.card:hover svg{{transform:scale(1.05)}}
.art{{background:var(--c);height:210px;overflow:hidden;flex:none}}
.art svg{{display:block;width:100%;height:100%;transition:transform .25s}}
.card div+div{{padding:16px 22px 22px}}
.card h2{{margin:0 0 6px;font-size:1.45rem;letter-spacing:-.02em;line-height:1.2}}
.card p{{margin:0;color:var(--soft);font-size:.98rem}}
footer{{margin-top:36px;color:var(--soft);font-size:.92rem}}
footer a,article a{{color:inherit}}
article.doc{{overflow-wrap:break-word}}
article.doc h2{{font-size:1.8rem;line-height:1.15;margin:36px 0 12px}}
article.doc img{{max-width:100%;width:auto;margin:12px 0}}
pre{{overflow-x:auto;background:var(--card);border:1.5px solid var(--line);border-radius:12px;padding:12px;font-size:.82rem;line-height:1.45}}
pre.out{{border-style:dashed}}
code{{font-family:ui-monospace,"Cascadia Code",Consolas,monospace;font-size:.92em}}
.scroll{{overflow-x:auto}}
td{{border:1px solid var(--line);padding:4px 10px}}
summary{{cursor:pointer;font-weight:700}}
article{{max-width:760px}}
article h1{{font-size:clamp(2.2rem,7vw,3.8rem);line-height:1.02}}
article img{{display:block;width:100%;height:auto;border-radius:14px;background:#fff;margin:0 0 24px}}
.links{{display:flex;flex-wrap:wrap;gap:10px}}
@media (prefers-reduced-motion:reduce){{.art svg{{transition:none}}.card:hover svg{{transform:none}}}}
</style>
</head>
<body>
<div class="wrap">
<div class="tools">{back}<button type="button" id="en" lang="en">EN</button><button type="button" id="es" lang="es">ES</button><button type="button" id="theme">&#9680;</button></div>
{body}
</div>
<script>
const T={texts};
const root=document.documentElement;
const save=(k,v)=>{{try{{localStorage.setItem(k,v)}}catch(e){{}}}};
function setLang(l){{
  root.lang=l;
  for(const e of document.querySelectorAll("[data-t]"))e.textContent=T[l][e.dataset.t];
  for(const k of ["en","es"])document.getElementById(k).setAttribute("aria-pressed",k===l);
  document.getElementById("theme").setAttribute("aria-label",l==="es"?"Cambiar tema":"Switch theme");
}}
for(const k of ["en","es"])document.getElementById(k).onclick=()=>{{setLang(k);save("pg-lang",k)}};
document.getElementById("theme").onclick=()=>{{
  const dark=root.dataset.theme?root.dataset.theme==="dark":matchMedia("(prefers-color-scheme:dark)").matches;
  root.dataset.theme=dark?"light":"dark";save("pg-theme",root.dataset.theme);
}};
let lang=null;try{{lang=localStorage.getItem("pg-lang")}}catch(e){{}}
setLang(lang==="es"||lang==="en"?lang:navigator.language.startsWith("es")?"es":"en");
</script>
</body>
</html>
"""


def page(title, body, en, es, back=""):
    texts = json.dumps({"en": en, "es": es}, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.format(title=html.escape(title), body=body, texts=texts, back=back)


def span(tag, key, en, attrs=""):
    return f'<{tag} data-t="{key}"{attrs}>{html.escape(en[key])}</{tag}>'


def front_page(names):
    en = {"h": "AI playground", "lead": "Small neural networks you can poke, train and watch learn. Pick one.",
          "foot": "Made by Eloi Egea.", "code": "Source code",
          "lic": "\u00a9 2026 Eloi Egea. Free for noncommercial use (PolyForm Noncommercial 1.0.0). Third-party parts keep their own licenses."}
    es = {"h": "Patio de IA", "lead": "Redes neuronales pequeñas para toquetear, entrenar y ver aprender. Elige una.",
          "foot": "Hecho por Eloi Egea.", "code": "Código fuente",
          "lic": "\u00a9 2026 Eloi Egea. Libre para uso no comercial (PolyForm Noncommercial 1.0.0). Las partes de terceros conservan sus licencias."}
    cards = []
    for n in names:
        d = DEMOS[n]
        for lang, texts in (("en", en), ("es", es)):
            texts[n + ".t"], texts[n + ".p"] = d[lang]
        cards.append(f'<a class="card" href="{n}/index.html" style="--c:{d["color"]}"><div class="art">{art(n)}</div>'
                     f'<div>{span("h2", n + ".t", en)}{span("p", n + ".p", en)}</div></a>')
    body = (f'<header>{span("h1", "h", en)}{span("p", "lead", en, " class=lead")}</header>\n'
            f'<main class="grid">{"".join(cards)}</main>\n'
            f'<footer>{span("span", "foot", en)} <a href="{REPO}" data-t="code">{en["code"]}</a>'
            f'<p><span data-t="lic">{html.escape(en["lic"])}</span> <a href="LICENSE">LICENSE</a> · '
            f'<a href="THIRD_PARTY_NOTICES.md">THIRD_PARTY_NOTICES</a></p></footer>')
    return page("AI playground", body, en, es)


def inline(text):
    """Markdown inside a line: code, images, links, bold. Everything else is escaped."""
    kept = []

    def keep(markup):
        kept.append(markup)
        return f"\x00{len(kept) - 1}\x00"

    def link(m):
        url = {"retos.ipynb": "notebook.html"}.get(m.group(2), m.group(2))
        return keep(f'<a href="{html.escape(url)}">') + m.group(1) + keep("</a>")

    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = re.sub(r"\$([^$]+)\$", lambda m: keep(f'<code class="math">{html.escape(m.group(1))}</code>'), text)
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",
                  lambda m: keep(f'<img src="{html.escape(m.group(2))}" alt="{html.escape(m.group(1))}">'), text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)
    text = re.sub(r"</?(?:details|summary)>", lambda m: keep(m.group()), text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(text, quote=False))
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)\*(?![\w*])", r"<em>\1</em>", text)
    while "\x00" in text:
        text = re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], text)
    return text


def markdown(text):
    """The part of Markdown the README and the notebook use."""
    out, para, lines, i = [], [], text.split("\n"), 0

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()

    def block(start, stop):
        nonlocal i
        got = []
        i += start
        while i < len(lines) and not stop(lines[i]):
            got.append(lines[i])
            i += 1
        return got

    while i < len(lines):
        line = lines[i]
        bare = line.strip()
        if bare.startswith("```") or bare == "$$" or (bare.startswith("$$") and bare.endswith("$$")):
            flush()
            if bare.startswith("$$") and bare != "$$":
                code = [bare.strip("$")]
            else:
                end = "```" if bare.startswith("`") else "$$"
                code = block(1, lambda x: x.strip() == end)
            out.append(f"<pre><code>{html.escape(chr(10).join(code))}</code></pre>")
        elif m := re.match(r"(#{1,4})\s+(.*)", line):
            flush()
            out.append(f"<h{len(m[1]) + 1}>{inline(m[2])}</h{len(m[1]) + 1}>")
        elif bare.startswith("|"):
            flush()
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in block(0, lambda x: not x.strip().startswith("|"))]
            rows = [r for r in rows if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            out.append('<div class="scroll"><table>' + "".join(
                "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")
            continue
        elif re.match(r"\s*(-|\d+\.)\s+", line):
            flush()
            tag = "ol" if bare[0].isdigit() else "ul"
            items = block(0, lambda x: not re.match(r"\s*(-|\d+\.)\s+", x))
            out.append(f"<{tag}>" + "".join(
                "<li>" + inline(re.sub(r"^\s*(-|\d+\.)\s+", "", x)) + "</li>" for x in items) + f"</{tag}>")
            continue
        elif re.fullmatch(r"</?details>|<summary>.*</summary>", bare):
            flush()
            out.append(inline(bare))
        elif not bare:
            flush()
        else:
            para.append(bare)
        i += 1
    flush()
    return "\n".join(out)


def notebook(path):
    out = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            out.append(markdown(source))
            continue
        out.append(f'<pre class="cell"><code>{html.escape(source)}</code></pre>')
        for result in cell.get("outputs", []):
            data = result.get("data", {})
            image = next((k for k in ("image/png", "image/gif") if k in data), None)
            if image:
                out.append(f'<img src="data:{image};base64,{"".join(data[image]).strip()}" alt="">')
            elif text := "".join(result.get("text", data.get("text/plain", ""))):
                out.append(f'<pre class="out">{html.escape(text)}</pre>')
    return "\n".join(out)


def neural_net_pages(folder):
    """The demo has no web page: write its front page plus pages to read the README, notebook and code."""
    name = folder.name
    en = {"h": DEMOS[name]["en"][0], "p": DEMOS[name]["en"][1],
          "how": "This one runs in Python, not in the browser. You can read all of it here. The challenge notebook comes blank, for you to solve.",
          "spoiler": "⚠️ Spoiler: the answers are in soluciones.py (and main.py). They are folded away under “Browse the code”.",
          "nb": "Challenge notebook (Spanish)", "readme": "Read how it works", "code": "Browse the code",
          "back": "← Demos", "alt": "Training loss, decision boundary and loss landscape"}
    es = {"h": DEMOS[name]["es"][0], "p": DEMOS[name]["es"][1],
          "how": "Este se ejecuta en Python, no en el navegador. Aquí puedes leerlo entero. El cuaderno de retos está en blanco, para que lo resuelvas.",
          "spoiler": "⚠️ Spoiler: las respuestas están en soluciones.py (y main.py). En «Ver el código» aparecen plegadas.",
          "nb": "Cuaderno de retos", "readme": "Cómo funciona (en inglés)", "code": "Ver el código",
          "back": "← Demos", "alt": "Pérdida, frontera de decisión y paisaje de pérdida"}
    def source(file):
        code = f"<pre><code>{html.escape((folder / file).read_text(encoding='utf-8'))}</code></pre>"
        if file in ("soluciones.py", "main.py"):  # they answer the challenges: folded until asked for
            return f"<details><summary>⚠️ SPOILER: {file} (answers to the challenges)</summary>{code}</details>"
        return f"<h2>{file}</h2>{code}"

    sources = "".join(source(f) for f in ("lab.py", "soluciones.py", "main.py", "requirements.txt")
                      if (folder / f).is_file())
    readers = {"readme": ("readme.html", markdown((folder / "README.md").read_text(encoding="utf-8"))),
               "nb": ("notebook.html", notebook(folder / "retos.ipynb") if (folder / "retos.ipynb").is_file() else ""),
               "code": ("code.html", sources)}
    readers = {k: v for k, v in readers.items() if v[1]}

    def nav(back_to, key):
        return (f'<a class="btn" href="{back_to}" data-t="{key}" style="margin-right:auto">'
                f'{html.escape(en[key])}</a>')

    img = (f'<img src="docs/img/network.png" alt="{en["alt"]}">' if (folder / "docs/img/network.png").is_file() else "")
    links = "".join(f'<a class="btn" href="{u}" data-t="{k}">{en[k]}</a>' for k, (u, _) in readers.items())
    body = (f'<article>{span("h1", "h", en)}{span("p", "p", en, " class=lead")}{img}{span("p", "how", en)}'
            f'<p class="links">{links}</p>{span("p", "spoiler", en)}</article>')
    (folder / "index.html").write_text(page(en["h"], body, en, es, back=nav("../index.html", "back")), encoding="utf-8")
    for key, (file, content) in readers.items():
        texts = [{**t, "up": "← " + t["h"]} for t in (en, es)]
        back = f'<a class="btn" href="index.html" data-t="up" style="margin-right:auto">← {html.escape(en["h"])}</a>'
        (folder / file).write_text(page(f'{en["h"]}: {en[key]}', f'<article class="doc">{content}</article>',
                                        texts[0], texts[1], back=back), encoding="utf-8")


def readme(names):
    rows = "\n".join(f"| [{DEMOS[n]['en'][0]}]({SITE}{n}/) | {DEMOS[n]['en'][1]} | [`{n}/`]({n}/) |" for n in names)
    return f"""# AI playground

Small neural network demos in one place: {SITE}

| Demo | What it does | Folder |
|---|---|---|
{rows}

Each folder has its own README with details, results and attributions.

## Updating

The demo folders are copies. Each demo is developed in a folder of the same name next to this
repository; `sync.py` copies them in, adds the link back to the front page, checks that no personal
paths, emails or keys slipped in, and rewrites `index.html` and this README.

```bash
python3 sync.py
python3 -m http.server   # then open http://localhost:8000
```

## License

Required Notice: Copyright 2026 Eloi Egea (https://github.com/TheEgea)

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE): free to use, change and share
for noncommercial purposes. Third-party software, models and data, and the model weights trained on
MNIST, are not covered by it and keep their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
"""


def missing_refs(folder):
    """Local files a page names in src/href but that were not copied."""
    text = (folder / "index.html").read_text(encoding="utf-8", errors="replace")
    refs = re.findall(r'<(?:script|img|link|source)\b[^>]*?\b(?:src|href)="(?![a-z]+:|#|/|\.\./)([^"?#${}+]+)"', text)
    return [r for r in refs if not (folder / r).exists()]


def main():
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--source", type=Path, default=HERE.parent)
    source = args.parse_args().source.resolve()
    names = [n for n in DEMOS if present(source, n)]
    if not names:
        sys.exit("No demos found; nothing changed.")
    stage = HERE / ".staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    for n in names:
        copy_demo(source / n, stage / n)
        adapt(stage / n, n)
        if n in PAGELESS:
            neural_net_pages(stage / n)
    # A demo already published stays, and stays listed, even if its source folder is not here.
    listed = [n for n in DEMOS if n in names or (HERE / n / "index.html").is_file()]
    (stage / "index.html").write_text(front_page(listed), encoding="utf-8")
    (stage / "README.md").write_text(readme(listed), encoding="utf-8")
    shutil.copyfile(Path(__file__), stage / "sync.py")
    found = scan(stage)
    if found:
        shutil.rmtree(stage)
        sys.exit("Privacy scan failed; nothing changed:\n  " + "\n  ".join(found))
    for n in names:
        shutil.rmtree(HERE / n, ignore_errors=True)
    for n in names + ["index.html", "README.md"]:
        (stage / n).replace(HERE / n)
    shutil.rmtree(stage)
    (HERE / ".nojekyll").touch()
    for n in names:
        for ref in missing_refs(HERE / n):
            print(f"WARNING {n}: page refers to {ref}, which was not copied")
    print("Copied:", ", ".join(names))
    print("Kept as published (no source here):", ", ".join(n for n in listed if n not in names) or "none")
    print("Not present yet:", ", ".join(n for n in DEMOS if n not in listed) or "none")


if __name__ == "__main__":
    main()
