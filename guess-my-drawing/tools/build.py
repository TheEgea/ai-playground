"""Assemble the self-contained index.html from src/ and model/."""
from pathlib import Path

root = Path(__file__).resolve().parent.parent
html = (root / "src" / "template.html").read_text(encoding="utf-8")
for mark, path in (("__MODEL__", "model/weights.json"), ("__EXAMPLES__", "model/examples.json"),
                   ("__NET__", "src/net.js")):
    html = html.replace(mark, (root / path).read_text(encoding="utf-8").strip(), 1)
(root / "index.html").write_text(html, encoding="utf-8")
print(f"index.html: {len(html.encode()) / 1024:.0f} KiB")
