"""Build the showcase as self-contained files, one per collection in web/data/:
dist/timepixel/index.html (arXiv) and dist/timepixel/<dataset>.html (e.g. oldbailey.html).

Code, styles, icon and data (gzip + base64, unpacked in the browser) are all inlined,
so each page opens straight from disk (file://) as well as from any static web host.

Usage: python3 scripts/build_site.py      (after ./run_pipeline.sh export)
"""
from __future__ import annotations

import base64
import gzip
import html as htmlesc
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
OUT = ROOT / "dist" / "timepixel"
MODULES = ["placement.js", "regions.js", "summary.js", "app.js"]   # dependencies first
DATA = ["meta.json", "docs.bin", "themes.json", "terms.bin", "terms.json", "titles.json"]


def bundle() -> str:
    """Concatenate the ES modules into one script: drop imports, keep code, refuse name clashes."""
    seen: dict[str, str] = {}
    parts = []
    for name in MODULES:
        src = (WEB / name).read_text()
        src = re.sub(r"^import .*?;\n", "", src, flags=re.M)
        src = re.sub(r"^export ", "", src, flags=re.M)
        for top in re.findall(r"^(?:async function|function|const|let|class)\s+([A-Za-z_$][\w$]*)", src, flags=re.M):
            if top in seen:
                raise SystemExit(f"name clash: {top} in {name} and {seen[top]}")
            seen[top] = name
        parts.append(f"// ---- {name}\n{src}")
    js = "\n".join(parts)
    if "</script" in js:
        raise SystemExit("bundle contains </script")
    return js


def page(dataset: str, js: str) -> str:
    src = WEB / "data" / dataset
    html = (WEB / "index.html").read_text()
    css = (WEB / "style.css").read_text()
    icon = base64.b64encode((WEB / "favicon.svg").read_bytes()).decode()
    meta = json.loads((src / "meta.json").read_text())["page"]
    data = {f: base64.b64encode(gzip.compress((src / f).read_bytes(), 9, mtime=0)).decode() for f in DATA}
    payload = ",\n".join(f'"{k}":"{v}"' for k, v in data.items())
    html = re.sub(r"<title>.*?</title>", f"<title>{htmlesc.escape(meta['title'])}</title>", html)
    html = re.sub(r'(<meta name="description" content=")[^"]*(")',
                  lambda m: m[1] + htmlesc.escape(meta["description"]) + m[2], html)
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>")
    html = html.replace('href="favicon.svg"', f'href="data:image/svg+xml;base64,{icon}"')
    html = html.replace('<script type="module" src="app.js"></script>',
                        f"<script>globalThis.TIMEPIXEL_DATASET = {json.dumps(dataset)};\n"
                        f"globalThis.TIMEPIXEL_DATA = {{\n{payload}}};</script>\n"
                        f'<script type="module">\n{js}\n</script>')
    if 'src="app.js"' in html or 'href="style.css"' in html:
        raise SystemExit("index.html did not have the expected script/style tags")
    return html


def main() -> None:
    js = bundle()
    datasets = sorted(d.name for d in (WEB / "data").iterdir() if (d / "meta.json").exists())
    if OUT.parent.exists():
        shutil.rmtree(OUT.parent)
    OUT.mkdir(parents=True)
    for dataset in datasets:
        out = OUT / ("index.html" if dataset == "arxiv" else f"{dataset}.html")
        out.write_text(page(dataset, js))
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
