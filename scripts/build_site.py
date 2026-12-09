"""Build the showcase as ONE self-contained file: dist/timepixel/index.html.

Code, styles, icon and data (gzip + base64, unpacked in the browser) are all inlined,
so the page opens straight from disk (file://) as well as from any static web host.

Usage: python3 scripts/build_site.py      (after ./run_pipeline.sh export)
"""
from __future__ import annotations

import base64
import gzip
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


def main() -> None:
    html = (WEB / "index.html").read_text()
    css = (WEB / "style.css").read_text()
    icon = base64.b64encode((WEB / "favicon.svg").read_bytes()).decode()
    data = {f: base64.b64encode(gzip.compress((WEB / "data" / f).read_bytes(), 9, mtime=0)).decode() for f in DATA}
    payload = ",\n".join(f'"{k}":"{v}"' for k, v in data.items())
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>")
    html = html.replace('href="favicon.svg"', f'href="data:image/svg+xml;base64,{icon}"')
    html = html.replace('<script type="module" src="app.js"></script>',
                        f"<script>globalThis.TIMEPIXEL_DATA = {{\n{payload}}};</script>\n"
                        f'<script type="module">\n{bundle()}\n</script>')
    if 'src="app.js"' in html or 'href="style.css"' in html:
        raise SystemExit("index.html did not have the expected script/style tags")
    if OUT.parent.exists():
        shutil.rmtree(OUT.parent)
    OUT.mkdir(parents=True)
    (OUT / "index.html").write_text(html)
    print(f"wrote {OUT / 'index.html'} ({(OUT / 'index.html').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
