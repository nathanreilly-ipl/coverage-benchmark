"""The labelling page: a local HTTP server (standard library and Pillow only) over an EvalSet.

The page gets the photo's id and image addresses by row number, nothing per photo beyond that: no
synthetic ids, labels, distances or the run's decision, so nothing on it says how the run judged a
photo. The one view of the run's decisions is /api/scores, recall and precision as they stood when
the number of answered photos last reached a multiple of `score_every` (score.snapshot), so no
single answer moves them.

    GET  /                       the page (page.html)
    GET  /api/state              the scale asked on, progress: answered, remaining, answers per kind
    GET  /api/queue?n=N          the next N unanswered photos, in the asking order
    GET  /api/item?ref=ID        one photo, with the person's current answer and matching image (to revise)
    GET  /api/history            answered photos, latest answer first
    GET  /api/scores             recall and precision, updated every `score_every` answers
    POST /api/answer             {"ref", "rating" (1-5) or "verdict", "seconds", "match"}: appends an answer;
                                 match, optional: [place among the images shown, render], from 0
    POST /api/<action>           a session's own actions (coverage-iterate: train, mode)
    GET  /img/<run>/r/<i>?size=  reference row i; /img/<run>/s/<j>/<m> image m of synthetic row j

`app` answers requests without a socket (method, path, body -> status, type, bytes, cacheable);
the server wraps it. It serves a session: a finished run's EvalSet (Single), or a coverage-iterate
Iteration, whose EvalSet (`es`) changes as batches are added and rounds go by; it adds its own
fields to /api/state under "iteration".
"""

from __future__ import annotations

import errno
import functools
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from PIL import Image

from . import score
from .evalset import SCALES, EvalError, EvalSet, kind

SIZES = {"tile": 640, "main": 1280, "full": 2400}       # longest side served, per use on the page
PAGE = Path(__file__).with_name("page.html")
SCORE_EVERY = 10

Response = tuple[int, str, bytes, bool]                # status, content type, body, cacheable


@functools.lru_cache(maxsize=2048)
def jpeg(path: str, side: int) -> bytes:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return buf.getvalue()


class Single:
    """A finished run's photos: one EvalSet, no actions of its own."""

    def __init__(self, es: EvalSet):
        self.es = es

    def state(self) -> dict:
        return {}

    def queue(self, n: int) -> list[int]:
        return self.es.queue(n)

    def scores(self, every: int) -> dict:
        return score.snapshot(self.es, every)

    def post(self, name: str, body: dict) -> dict:
        raise KeyError(name)


def app(source, scale: str = "rating", score_every: int = SCORE_EVERY) -> Callable[..., Response]:
    """respond(method, path, body=b"") for the page and its API, over an EvalSet or a session.
    `scale`: what the page asks for, ratings 1-5 or verdicts (SCALES); either kind of answer is stored."""
    if scale not in SCALES:
        raise ValueError(f"scale {scale!r}: one of {', '.join(SCALES)}")
    if score_every < 1:
        raise ValueError(f"score_every {score_every}: at least 1")
    session = Single(source) if isinstance(source, EvalSet) else source
    lock = threading.Lock()

    def item(es: EvalSet, i: int, answers: dict) -> dict:
        ref, run = es.ref_ids[i], es.fingerprint    # in image addresses: another run is not a cache hit
        rec = answers.get(ref)
        return {"ref": ref, "position": es.position(i), "image": f"/img/{run}/r/{i}",
                "tiles": [[f"/img/{run}/s/{j}/{m}" for m in range(len(es.syn_images[j]))] for j in es.shown[i]],
                "answer": kind(rec) if rec else None, "match": es.match(i, rec) if rec else None}

    def state() -> dict:
        es = session.es
        return {"run": es.run_dir.name, "run_dir": str(es.run_dir), "show": es.show, "scale": scale,
                "score_every": score_every, "match": True,
                "rows": "scenes" if any(len(r) > 1 for r in es.syn_images) else "images", **es.progress(),
                **session.state()}

    def js(obj, code: int = 200) -> Response:
        return code, "application/json", json.dumps(obj).encode(), False

    def text(code: int, msg: str) -> Response:
        return code, "text/plain; charset=utf-8", msg.encode(), False

    def get(path: str) -> Response:
        u = urlparse(path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        parts = u.path.strip("/").split("/")
        if u.path == "/":
            return 200, "text/html; charset=utf-8", PAGE.read_bytes(), False
        if u.path == "/api/state":
            return js(state())
        if u.path == "/api/queue":
            with lock:                       # may add a batch
                rows = session.queue(max(1, min(int(q.get("n", 3)), 20)))
                es = session.es
                answers = es.answers()
                return js([item(es, i, answers) for i in rows])
        es = session.es
        if u.path == "/api/item":
            return js(item(es, es.row(q.get("ref", "")), es.answers()))
        if u.path == "/api/history":
            current = es.answers()           # latest first by file order: times are to the second, answers can be quicker
            return js([{"ref": r["ref"], "answer": kind(r)} for r in reversed(es.records) if current.get(r["ref"]) is r])
        if u.path == "/api/scores":
            return js(session.scores(score_every))
        if parts[0] == "img" and len(parts) >= 4 and parts[1] == es.fingerprint:
            side = SIZES[q.get("size", "tile")]
            if parts[2] == "r" and len(parts) == 4:
                img = es.ref_images[int(parts[3])]
            elif parts[2] == "s" and len(parts) == 5:
                img = es.syn_images[int(parts[3])][int(parts[4])]
            else:
                raise KeyError(u.path)
            return 200, "image/jpeg", jpeg(str(img), side), True
        return text(404, f"no {u.path}")

    def respond(method: str, path: str, body: bytes = b"") -> Response:
        try:
            if method == "GET":
                return get(path)
            if method == "POST" and urlparse(path).path == "/api/answer":
                a = json.loads(body or b"{}")
                verdict, rating = a.get("verdict"), a.get("rating")
                with lock:
                    session.es.answer(str(a.get("ref", "")), None if verdict is None else str(verdict), rating,
                                      a.get("seconds"), a.get("match"))
                    return js(state())
            if method == "POST" and urlparse(path).path.startswith("/api/"):
                with lock:
                    return js(session.post(urlparse(path).path[len("/api/"):], json.loads(body or b"{}")))
            return text(404, f"no {method} {path}")
        except EvalError as e:
            return text(400, str(e))
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            return text(400 if method == "POST" else 404, f"cannot {method} {path}")

    return respond


class _Server6(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def make_servers(es, host: str = "localhost", port: int = 8765, scale: str = "rating",
                 score_every: int = SCORE_EVERY) -> list[ThreadingHTTPServer]:
    """One server per address `host` resolves to, all on one port: `localhost` is both 127.0.0.1
    and ::1, so a client or a port forwarder that dials either reaches the page. An address family
    the machine lacks is skipped; any other failure (the port in use) closes them all and raises."""
    handler = _handler(app(es, scale, score_every))
    addrs = list(dict.fromkeys((fam, sa[0]) for fam, _, _, _, sa in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    servers, missing = [], None
    try:
        for fam, addr in addrs:
            cls = _Server6 if fam == socket.AF_INET6 else ThreadingHTTPServer
            try:
                servers.append(cls((addr, servers[0].server_address[1] if servers else port), handler))
            except OSError as e:
                if e.errno not in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT):
                    raise
                missing = e
        if not servers:
            raise missing or OSError(errno.EADDRNOTAVAIL, f"{host} resolves to no address")
    except OSError:
        for s in servers:
            s.server_close()
        raise
    return servers


def url(servers: list[ThreadingHTTPServer], host: str) -> str:
    port = servers[0].server_address[1]
    return f"http://{host if ':' not in host else f'[{host}]'}:{port}/"


def serve(servers: list[ThreadingHTTPServer]) -> None:
    """Serve until interrupted (Ctrl-C), then close every server."""
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    finally:
        for s in servers:
            if s is not servers[0]:
                s.shutdown()
            s.server_close()


def _handler(respond: Callable[..., Response]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code: int, ctype: str, body: bytes, cache: bool) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(*respond("GET", self.path))

        def do_POST(self):
            self._send(*respond("POST", self.path, self.rfile.read(int(self.headers.get("Content-Length") or 0))))

    return Handler
