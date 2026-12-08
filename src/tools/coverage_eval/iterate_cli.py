"""coverage-iterate: rounds of human eval on Places365 photos alone, each round fitting directions to
remove from a run's space so its covered/uncovered calls follow a person's.

    coverage-iterate --run RUN_DIR                 serve the page (starts RUN_DIR/iterations/places365)
    coverage-iterate --run RUN_DIR --name NAME     another iteration of the same run
    coverage-iterate --run RUN_DIR --status        rounds, answers, directions, test scores
    coverage-iterate --run RUN_DIR --train         train the current round from the command line
    coverage-iterate --run RUN_DIR --export [R]    the run measured again in round R's space (default: current)

Each batch draws a stand-in synthetic set of pool photos (synthetic.size, like the run's synthetic set
by category) and asks about `batch` reference photos, each shown with the stand-ins nearest it in the
round's space; the page never shows the k-NN decision. Rate as in coverage-eval, optionally picking
the matching image first. "Train next round" fits directions from this round's answers (nothing
happens until there are enough of them), then offers a precision/recall test on fixed held-out
photos, or the next round. The test is open from any round, round 0 included (the baseline).

Settings: config/iterate.yaml, overridden by --set KEY.PATH=VALUE (e.g. --set train.min_answers=40).
An iteration keeps the photo, batch and candidate settings it was started with, and its stand-in
count until --set synthetic.size=N changes it for new batches; training settings apply from the
next training on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="coverage-iterate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, metavar="RUN_DIR", help="a finished coverage-bench run directory")
    ap.add_argument("--name", default="places365", help="the iteration, under RUN_DIR/iterations/ (default places365)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE", dest="sets",
                    help="override a setting of config/iterate.yaml (repeatable)")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--status", action="store_true", help="print the iteration's rounds and exit")
    what.add_argument("--train", action="store_true", help="train the current round, as the page's button does")
    what.add_argument("--export", nargs="?", const=-1, type=int, metavar="ROUND",
                      help="measure the run again in a round's space, into round_NN/run/ (default: the current round)")
    ap.add_argument("--host", default="localhost", help="address to listen on (default localhost: 127.0.0.1 and ::1)")
    ap.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    return ap


def main(argv=None) -> int:
    from . import server
    from .evalset import EvalError
    from .iterate import Iteration
    a = parser().parse_args(argv)
    try:
        it = Iteration(a.run, a.name, a.sets, log=_log)
        if a.status:
            print(it.status())
            return 0
        if a.train:
            if it.mode == "prompt":
                it.set_mode("train")
            out = it.train()
            print(out.get("message") or f"round {out['trained']['round']} trained: {out['trained']['kept']} "
                  f"direction(s) kept; round {out['trained']['next_round']} ready")
            return 0 if out["ok"] else 1
        if a.export is not None:
            print(it.export(None if a.export < 0 else a.export))
            return 0
        try:
            servers = server.make_servers(it, a.host, a.port, "rating", it.settings["score_every"])
        except OSError as e:
            raise EvalError(f"cannot listen on {a.host}:{a.port} ({e.strerror}); pass another --port") from None
        port = servers[0].server_address[1]
        _log(f"{it.dir}: round {it.round} ({it.mode})")
        _log("listening on " + ", ".join(f"{s.server_address[0]}:{port}" for s in servers))
        print(f"serving {server.url(servers, a.host)}  (Ctrl-C stops)", flush=True)
        try:
            server.serve(servers)
        except KeyboardInterrupt:
            pass
        return 0
    except (ValueError, FileNotFoundError) as e:      # EvalError, ConfigError, FormatError, ...
        print(f"coverage-iterate: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
