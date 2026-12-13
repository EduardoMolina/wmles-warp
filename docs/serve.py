"""Build the manuals and keep them live: rebuild when the code, cases, tests or results change.

    python docs/serve.py                 # build, serve on http://127.0.0.1:8000, rebuild and reload on change
    python docs/serve.py --build         # build once into docs/_build/html (warnings are errors)
    python docs/serve.py --tests         # run the test suite first and record its outcome in the test catalogue

Needs the packages of the ``docs`` extra of pyproject.toml (Sphinx, pydata-sphinx-theme, sphinxcontrib-bibtex,
markdown-it-py); no Warp kernel is compiled.
"""

import argparse
import http.server
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
OUT = DOCS / "_build" / "html"
WATCHED = {"docs": (".rst", ".md", ".py", ".bib", ".css", ".js"), "src": (".py",), "tests": (".py",), "cases": (".yaml",),
           "verification": (".py", ".sh", ".md", ".json", ".csv", ".png")}
RELOAD = b"""<script>(() => { let v; setInterval(async () => { try {
const t = await (await fetch("/__version")).text(); if (v && t !== v) location.reload(); v = t; } catch {} }, 1000); })()</script>"""


def snapshot() -> dict:
    out = {}
    for folder, suffixes in WATCHED.items():
        for p in (ROOT / folder).rglob("*"):
            rel = p.relative_to(ROOT).parts
            if p.suffix in suffixes and "_build" not in rel and not any(d.startswith("out") for d in rel[:-1]):
                try:
                    out[p] = p.stat().st_mtime_ns
                except FileNotFoundError:
                    pass
    return out


def build(strict: bool) -> int:
    cmd = [sys.executable, "-m", "sphinx", "-q", "-b", "html", "-d", str(DOCS / "_build" / "doctrees")]
    if strict:
        cmd += ["-W", "--keep-going", "-E"]
    return subprocess.run([*cmd, str(DOCS), str(OUT)]).returncode


def run_tests() -> int:
    (DOCS / "_build").mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings",
                           f"--junitxml={DOCS / '_build' / 'junit.xml'}"], cwd=ROOT).returncode


class Handler(http.server.SimpleHTTPRequestHandler):
    version = "0"

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if path.is_dir():
            path = path / "index.html"
        if self.path == "/__version":
            return self.reply(Handler.version.encode(), "text/plain")
        if path.suffix == ".html" and path.exists():
            return self.reply(path.read_bytes().replace(b"</body>", RELOAD + b"</body>"), "text/html; charset=utf-8")
        super().do_GET()

    def reply(self, body: bytes, kind: str):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="build once, with warnings as errors, and exit")
    ap.add_argument("--tests", action="store_true", help="run the test suite first and record the outcome")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.tests:
        run_tests()
    code = build(strict=args.build)
    if args.build:
        print(f"{'built' if code == 0 else 'failed'}: {OUT / 'index.html'}")
        return code
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(OUT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{args.port} (Ctrl-C stops; rebuilds when src, tests, cases, verification or docs change)")
    seen = snapshot()
    try:
        while True:
            time.sleep(1.0)
            now = snapshot()
            if now != seen:
                changed = [p.relative_to(ROOT).as_posix() for p in now.keys() | seen.keys() if now.get(p) != seen.get(p)]
                print("changed:", ", ".join(sorted(changed)[:5]), flush=True)
                seen = now
                build(strict=False)
                Handler.version = str(time.time())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
