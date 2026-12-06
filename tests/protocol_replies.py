# SPDX-License-Identifier: GPL-3.0-only
"""Drive the engine through its real pipes; every search must emit exactly one reply."""
import subprocess
import sys
import tempfile
from pathlib import Path


class WeightLoadError(AssertionError):
    pass


def check(engine, weight=None):
    with subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
        def send(command):
            proc.stdin.write((command + "\n").encode())

        def receive(prefix, *, setting_weight=False):
            for line in iter(proc.stdout.readline, b""):
                if line.startswith(prefix):
                    return line
                if line.startswith(b"info string ") and prefix != b"uciok":
                    if setting_weight:
                        raise WeightLoadError(line.decode(errors="replace").strip())
                    raise AssertionError(f"unexpected engine diagnostic: {line!r}")
                if line.startswith(b"bestmove "):
                    raise AssertionError(f"unexpected engine reply: {line!r}")
            raise AssertionError(f"EOF waiting for {prefix!r}")

        try:
            send("uci")
            receive(b"uciok")
            send("setoption name Threads value 1")
            send("setoption name Hash value 32")
            send("isready")
            receive(b"readyok")
            if weight:
                send("setoption name NNUEFile value " + weight)
                send("isready")
                receive(b"readyok", setting_weight=True)
            for _ in range(80):
                send("position startpos moves 7,7 8,8 6,7")
                send("go movetime 80")
                if receive(b"bestmove ").strip() == b"bestmove none":
                    raise AssertionError("no move from a nonterminal position")

            # Swap1 UCI protocol checks: ply-0 balance point, one-shot `go ... swapable`, and restore.
            send("setoption name Swap1 value true")
            send("isready")
            receive(b"readyok")
            send("position startpos")
            send("go depth 1")
            if receive(b"bestmove ").strip() != b"bestmove 7,1":
                raise AssertionError("Swap1 opening must return bestmove 7,1")
            send("position startpos moves 7,7")
            send("go nodes 600")
            reply_no_swap = receive(b"bestmove ").strip()
            if reply_no_swap in (b"bestmove none", b"bestmove swap"):
                raise AssertionError(f"unexpected reply without swapable: {reply_no_swap!r}")
            send("position startpos moves 0,0")
            send("go infinite swapable")
            send("stop")
            reply_zero = receive(b"bestmove ").strip()
            if reply_zero in (b"bestmove none", b"bestmove swap"):
                raise AssertionError(f"immediate stop on 0,0 must not swap: {reply_zero!r}")
            send("position startpos moves 0,0 7,7 4,4")
            send("go nodes 600")
            if receive(b"bestmove ").strip() in (b"bestmove none", b"bestmove swap"):
                raise AssertionError("wide Swap1 history returned invalid reply")
            send("position startpos moves 4,4 7,7 0,0")
            send("go nodes 600")
            if receive(b"bestmove ").strip() in (b"bestmove none", b"bestmove swap"):
                raise AssertionError("narrow Swap1 history returned invalid reply")
            if weight:
                send("position startpos moves 7,7")
                send("go nodes 1500 swapable")
                if receive(b"bestmove ").strip() != b"bestmove swap":
                    raise AssertionError("Swap1 NNUE must swap against center (7,7) when swapable")
                send("position startpos moves 0,0")
                send("go nodes 2500 swapable")
                reply_corner = receive(b"bestmove ").strip()
                if reply_corner in (b"bestmove none", b"bestmove swap"):
                    raise AssertionError(f"Swap1 NNUE must refute corner (0,0) instead of swapping: {reply_corner!r}")
            send("setoption name Swap1 value false")
            send("isready")
            receive(b"readyok")
            send("position startpos")
            send("go depth 1")
            if receive(b"bestmove ").strip() != b"bestmove 7,7":
                raise AssertionError("Disabling Swap1 must restore center opening 7,7")

            # This command waits for the last search before acknowledging isready.
            # A duplicate consumed above otherwise masquerades as the next reply.
            send("ucinewgame")
            send("isready")
            receive(b"readyok")
            send("quit")
            for line in proc.stdout:
                if line.startswith(b"bestmove "):
                    raise AssertionError(f"extra reply at shutdown: {line!r}")
            if proc.wait() != 0:
                raise AssertionError(f"engine exit {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    if sys.argv[2:] == ["--check-missing-weight"]:
        with tempfile.TemporaryDirectory() as directory:
            try:
                check(sys.argv[1], str(Path(directory) / "missing-weight.lz4"))
            except WeightLoadError:
                pass  # The NNUEFile command failed before the search loop.
            else:
                raise AssertionError("engine accepted a missing weight")
    else:
        check(*sys.argv[1:])
