"""Local web app: drop an STL, train a detector for it, download the ONNX model.

python server.py, then open http://127.0.0.1:8765. It listens on this machine
only and runs one training job at a time.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from studio import synth

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "jobs"
MAX_UPLOAD = 100 * 1024 * 1024
FILES = {"samples.jpg": "image/jpeg", "detections.jpg": "image/jpeg"}
lock = threading.Lock()
running = None      # (job id, process)


def clamp(value, low, high, default):
    try:
        return min(max(int(value), low), high)
    except (TypeError, ValueError):
        return default


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json", extra=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """Reject requests addressed to another host name (DNS rebinding)."""
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "local requests only"})
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, (ROOT / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
        found = re.fullmatch(r"/jobs/([0-9a-f]{12})/([\w.\-]+)", path)
        if found:
            folder, name = JOBS / found[1], found[2]
            file = folder / name
            if file.is_file():
                if name == "status.json":
                    status = json.loads(file.read_text())
                    with lock:
                        dead = running and running[0] == found[1] and running[1].poll() is not None
                    if dead and status["stage"] not in ("done", "failed"):
                        status.update(stage="failed", error="the job stopped; see log.txt in its folder")
                    return self.reply(200, status)
                if name in FILES:
                    return self.reply(200, file.read_bytes(), FILES[name])
                if name.endswith(".onnx"):
                    return self.reply(200, file.read_bytes(), "application/octet-stream",
                                      [("Content-Disposition", f'attachment; filename="{name}"')])
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        global running
        url = urlparse(self.path)
        # A custom header cannot be sent by another site without a preflight, which is never granted.
        if not self.local() or self.headers.get("X-Studio") != "1":
            return self.reply(403, {"error": "local requests only"})
        if url.path != "/train":
            return self.reply(404, {"error": "not found"})
        length = clamp(self.headers.get("Content-Length"), 0, MAX_UPLOAD + 1, 0)
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {"error": "the STL must be between 1 byte and 100 MB"})
        body = self.rfile.read(length)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        name = re.sub(r"[^a-z0-9_]+", "_", query.get("name", "").lower()).strip("_")[:32] or "object"
        with lock:
            if running and running[1].poll() is None:
                return self.reply(409, {"error": "a training job is already running"})
            job = uuid.uuid4().hex[:12]
            folder = JOBS / job
            folder.mkdir(parents=True)
            (folder / "upload.stl").write_bytes(body)
            try:
                synth.normalize_stl(folder / "upload.stl", folder / "object.stl")
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
            (folder / "status.json").write_text(json.dumps({
                "name": name, "stage": "queued", "progress": 0.0,
                "images": clamp(query.get("images"), 100, 20000, 3000),
                "epochs": clamp(query.get("epochs"), 1, 200, 30),
                "upright": query.get("upright") == "1"}))
            env = dict(os.environ, MUJOCO_GL="egl", OMP_NUM_THREADS="1", PYTHONPATH=str(ROOT))
            log = (folder / "log.txt").open("w")
            running = job, subprocess.Popen([sys.executable, "-m", "studio.job", str(folder)], cwd=ROOT, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
        self.reply(200, {"job": job})

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    JOBS.mkdir(exist_ok=True)
    print(f"open http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
