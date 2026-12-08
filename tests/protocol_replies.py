# SPDX-License-Identifier: GPL-3.0-only
"""Drive the engine through its real pipes; every search must emit exactly one reply."""
import shutil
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
                send("setoption name NNUEHugePages value off")
                send("isready")
                receive(b"readyok")
                send("setoption name NNUEFile value " + weight)
                send("isready")
                receive(b"readyok", setting_weight=True)
                send("position startpos moves 7,7 8,8 6,7")
                send("go nodes 200")
                if receive(b"bestmove ").strip() == b"bestmove none":
                    raise AssertionError("no move with NNUEHugePages=off")
                send("setoption name NNUEHugePages value on")
                send("isready")
                receive(b"readyok")
                send("position startpos moves 7,7 8,8 6,7")
                send("go nodes 200")
                if receive(b"bestmove ").strip() == b"bestmove none":
                    raise AssertionError("no move with NNUEHugePages=on")
                send("setoption name NNUEHugePages value auto")
                send("isready")
                receive(b"readyok")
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



def _read_linux_thp_kb(pid):
    if sys.platform != "linux":
        return None
    try:
        enabled = Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text()
    except OSError:
        return None
    if "[madvise]" not in enabled:
        return None
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def check_hugepages_regressions(engine, weight):
    # Regression 1: toggling NNUEHugePages after moving/removing the weight file on disk
    # must reallocate from the in-memory weights instead of reopening the path and aborting.
    with tempfile.TemporaryDirectory() as directory:
        copied = Path(directory) / "moved-weight.lz4"
        shutil.copyfile(weight, copied)
        with subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
            def send(command):
                proc.stdin.write((command + "\n").encode())

            def receive(prefix):
                for line in iter(proc.stdout.readline, b""):
                    if line.startswith(prefix):
                        return line
                raise AssertionError(f"EOF waiting for {prefix!r}")

            try:
                send("uci")
                receive(b"uciok")
                send("setoption name Hash value 16")
                send("setoption name Threads value 1")
                send("setoption name NNUEFile value " + str(copied))
                send("isready")
                receive(b"readyok")
                send("position startpos moves 7,7 8,8 6,7")
                send("go depth 6")
                baseline_move = receive(b"bestmove ").strip()
                if baseline_move == b"bestmove none":
                    raise AssertionError("no move before removing weight file")

                copied.unlink()
                for mode in ("off", "on", "auto"):
                    send("setoption name NNUEHugePages value " + mode)
                    send("isready")
                    receive(b"readyok")
                    send("position startpos moves 7,7 8,8 6,7")
                    send("go depth 6")
                    move = receive(b"bestmove ").strip()
                    if move != baseline_move:
                        raise AssertionError(
                            f"move mismatch after deleting weight and setting NNUEHugePages={mode}: "
                            f"{move!r} != {baseline_move!r}"
                        )
                send("quit")
                if proc.wait() != 0:
                    raise AssertionError(f"engine exit {proc.returncode} after moved-weight toggle")
            finally:
                if proc.poll() is None:
                    proc.kill()

    # Regression 2: a failed interactive `bench` must restore the parent engine's thread count
    # so Threads=16 under NNUEHugePages=auto does not fall back to single-thread evaluator THP.
    with tempfile.TemporaryDirectory() as directory:
        missing = Path(directory) / "missing-bench.lz4"
        with subprocess.Popen(
            [engine],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        ) as proc:
            def send(command):
                proc.stdin.write((command + "\n").encode())

            def receive(prefix):
                for line in iter(proc.stdout.readline, b""):
                    if line.startswith(prefix):
                        return line
                raise AssertionError(f"EOF waiting for {prefix!r}")

            try:
                send("uci")
                receive(b"uciok")
                send("setoption name Hash value 16")
                send("setoption name Threads value 16")
                send("setoption name NNUEHugePages value auto")
                send("setoption name NNUEFile value " + weight)
                send("isready")
                receive(b"readyok")

                send(f"bench 1 {missing}")
                send("isready")
                receive(b"readyok")

                send("position startpos moves 7,7 8,8 6,7")
                send("go depth 10")
                if receive(b"bestmove ").strip() == b"bestmove none":
                    raise AssertionError("no move after failed interactive bench")

                thp_kb = _read_linux_thp_kb(proc.pid)
                if thp_kb is not None and thp_kb > 80 * 1024:
                    raise AssertionError(
                        f"failed bench leaked single-thread evaluator THP into 16-thread engine: "
                        f"AnonHugePages={thp_kb / 1024:.1f} MiB"
                    )

                send("quit")
                if proc.wait() != 0:
                    raise AssertionError(f"engine exit {proc.returncode} after failed interactive bench")
            finally:
                if proc.poll() is None:
                    proc.kill()


def check_database_protocol(engine_path: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "uci_test.db"
        proc = subprocess.Popen(
            [engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            def send(cmd: str) -> None:
                proc.stdin.write((cmd + "\n").encode("ascii"))
                proc.stdin.flush()

            def receive(prefix: bytes) -> bytes:
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise AssertionError(f"EOF waiting for {prefix!r}")
                    if line.startswith(prefix):
                        return line

            send("uci")
            seen_db_opt = False
            seen_book_opt = False
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError("EOF waiting for uciok")
                if b"option name DatabaseFile" in line:
                    seen_db_opt = True
                if b"option name DatabaseBookMinDepth" in line:
                    seen_book_opt = True
                if line.strip() == b"uciok":
                    break
            if not seen_db_opt or not seen_book_opt:
                raise AssertionError("DatabaseFile or DatabaseBookMinDepth option missing from uci output")

            send("setoption name DatabaseBookMinDepth value 16")
            send("setoption name DatabaseBookMinDepth value 0")
            send(f"setoption name DatabaseFile value {db_path}")
            send("position startpos moves 7,7 8,8 2,2")
            send("dbput label ! value 77 depth 6 bound exact text forced test")
            receive(b"info string db put ok")
            send("dbquery")
            hit = receive(b"info string db hit")
            if b"label !" not in hit or b"value 77" not in hit or b"text forced test" not in hit:
                raise AssertionError(f"unexpected dbquery reply: {hit!r}")

            send("dbsave")
            receive(b"info string db saved")
            if not db_path.is_file():
                raise AssertionError("dbsave did not create database file")

            # Verify child query & root forced move playout from parent position.
            send("position startpos moves 7,7 8,8")
            send("dbchildren")
            child = receive(b"info string dbchild ")
            if b"2,2" not in child or b"label !" not in child:
                raise AssertionError(f"unexpected dbchildren reply: {child!r}")
            receive(b"info string dbchildren count 1")

            send("go depth 4")
            bm = receive(b"bestmove ").strip()
            if bm != b"bestmove 2,2":
                raise AssertionError(f"expected forced DB bestmove 2,2, got {bm!r}")

            send("position startpos moves 7,7 8,8 2,2")
            send("dbdel")
            receive(b"info string db del removed")
            send("dbquery")
            receive(b"info string db miss")

            bundled_db = Path(__file__).resolve().parents[1] / "data" / "freestyle15.db"
            if bundled_db.is_file():
                send("setoption name DatabaseReadonly value true")
                send(f"setoption name DatabaseFile value {bundled_db}")
                send("dbinfo")
                info_line = receive(b"info string db loaded ")
                if b"records " not in info_line:
                    raise AssertionError(f"unexpected bundled dbinfo: {info_line!r}")
                send("position startpos")
                send("dbquery")
                empty_hit = receive(b"info string db hit ")
                if b"label none" not in empty_hit:
                    raise AssertionError(f"bundled DB empty board must be label none: {empty_hit!r}")
                send("position startpos moves 2,11")
                send("dbquery")
                receive(b"info string db hit ")
                send("position startpos moves 7,7 7,6 8,6")
                send("dbquery")
                receive(b"info string db hit ")

            send("quit")
            if proc.wait() != 0:
                raise AssertionError(f"engine exit {proc.returncode} in check_database_protocol")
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
        check_database_protocol(sys.argv[1])
        if len(sys.argv) >= 3 and sys.argv[2]:
            check_hugepages_regressions(sys.argv[1], sys.argv[2])
