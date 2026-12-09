"""Serve web/ for development without browser caching (python3 scripts/serve.py [port]).

python3 -m http.server sends no cache headers, so browsers keep stale JavaScript after
edits; this server tells them to fetch every file again.
"""
import functools
import http.server
import sys
from pathlib import Path


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
handler = functools.partial(NoCache, directory=str(Path(__file__).resolve().parent.parent / "web"))
print(f"http://localhost:{port}/")
http.server.ThreadingHTTPServer(("", port), handler).serve_forever()
