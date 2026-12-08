"""coverage-eval: a person's judgements of a finished run's coverage decisions, and the run's recall
against them.

    coverage-eval --run RUN_DIR [--show N] [--port 8765]     serve the labelling page (ratings 1-5)
    coverage-eval --run RUN_DIR --scale verdict              ... asking covered / not covered / unsure
    coverage-eval --run RUN_DIR --score                       score the run against the answers so far

The page shows one reference photo at a time, in a fixed random order, skipping photos already
answered for this run, beside the N synthetic images (default 8) nearest to it in the run's final
space: the vectors and distance the run's k-NN coverage was measured with. It asks whether the
synthetic set covers the photo and never shows the run's own decision. Answers are appended to
RUN_DIR/human_eval/answers.jsonl, so labelling can stop and resume at any point.

The default scale is a rating from 1 (nothing covers the photo) to 5 (a synthetic image matches it as
closely as is reasonably possible), 3 being neutral or unsure. --scale verdict asks covered, not
covered or unsure instead. Both kinds are scored together: 1-2 and not covered are uncovered, 4-5
and covered are covered, 3 and unsure are left out.

The page's Scores panel (hidden until opened, key P) shows the run's recall and precision against the
answers, as they stood at the last multiple of --score-every answers (default 10), so the run's call
on any single photo cannot be read off a change.

The server listens on localhost (127.0.0.1 and ::1); from VS Code (remote or tunnel), open the
forwarded port in the Ports panel.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parser() -> argparse.ArgumentParser:
    from .evalset import DEFAULT_SHOW, SCALES
    ap = argparse.ArgumentParser(prog="coverage-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, metavar="RUN_DIR",
                    help="a finished coverage-bench run directory (its settings, vectors and decisions)")
    ap.add_argument("--show", type=int, metavar="N",
                    help=f"synthetic images shown per photo (default {DEFAULT_SHOW}, or what the run's answers used)")
    ap.add_argument("--scale", choices=SCALES, default="rating",
                    help="what the page asks for: rating, 1 to 5 (default), or verdict, covered / not covered / unsure")
    ap.add_argument("--score-every", type=int, default=10, metavar="K",
                    help="the page's scores panel moves only every K answers (default 10)")
    ap.add_argument("--score", action="store_true", help="print the run's recall against the answers so far")
    ap.add_argument("--host", default="localhost",
                    help="address to listen on (default localhost: both 127.0.0.1 and ::1)")
    ap.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    return ap


def main(argv=None) -> int:
    from . import evalset, score, server
    a = parser().parse_args(argv)
    try:
        es = evalset.load(a.run, a.show, log=_log)
        if a.score:
            print(score.text(score.score(es)))
            return 0
        try:
            servers = server.make_servers(es, a.host, a.port, a.scale, a.score_every)
        except OSError as e:
            raise evalset.EvalError(f"cannot listen on {a.host}:{a.port} ({e.strerror}); pass another --port") from None
        p = es.progress()
        port = servers[0].server_address[1]
        _log(f"{p['answered']} of {p['total']} photos answered for this run; answers go to {es.path}")
        _log("listening on " + ", ".join(f"{s.server_address[0]}:{port}" for s in servers)
             + f"; in VS Code, open port {port} from the Ports panel (Forward a Port if it is not listed)")
        print(f"serving {server.url(servers, a.host)}  (Ctrl-C stops)", flush=True)
        try:
            server.serve(servers)
        except KeyboardInterrupt:
            pass
        return 0
    except (ValueError, FileNotFoundError) as e:      # EvalError, FormatError, ...
        print(f"coverage-eval: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
