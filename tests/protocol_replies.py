# SPDX-License-Identifier: GPL-3.0-only
"""Drive the engine through its real pipes; every search must emit exactly one reply."""
import subprocess
import sys


def check(engine, weight=None):
    with subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
        def send(command):
            proc.stdin.write((command + "\n").encode())

        def receive(prefix):
            for line in iter(proc.stdout.readline, b""):
                if line.startswith(prefix):
                    return line
                if line.startswith(b"bestmove ") or line.startswith(b"info string error"):
                    raise AssertionError(f"unexpected engine reply: {line!r}")
            raise AssertionError(f"EOF waiting for {prefix!r}")

        try:
            send("uci")
            receive(b"uciok")
            send("setoption name Threads value 1")
            send("setoption name Hash value 32")
            if weight:
                send("setoption name NNUEFile value " + weight)
            send("isready")
            receive(b"readyok")
            for _ in range(80):
                send("position startpos moves 7,7 8,8 6,7")
                send("go movetime 80")
                if receive(b"bestmove ").strip() == b"bestmove none":
                    raise AssertionError("no move from a nonterminal position")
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
    check(*sys.argv[1:])
