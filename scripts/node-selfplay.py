"""Deterministic 15x15 freestyle self-play. A watchdog failure aborts the run."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import queue
import random
import subprocess
import threading
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def won(moves):
    x, y = moves[-1]
    stones = set(moves[(len(moves)-1) % 2::2])
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for sign in (-1, 1):
            xx, yy = x + dx * sign, y + dy * sign
            while (xx, yy) in stones:
                n += 1
                xx, yy = xx + dx * sign, yy + dy * sign
        if n >= 5:
            return True
    return False


class Engine:
    def __init__(self, executable, log, timeout):
        self.timeout = timeout
        self.p = subprocess.Popen([str(executable)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log, text=True, encoding='utf-8', errors='replace', bufsize=1)
        self.lines = queue.Queue()
        def read():
            for line in self.p.stdout:
                self.lines.put(line.strip())
            self.lines.put(None)
        threading.Thread(target=read, daemon=True).start()

    def send(self, command):
        self.p.stdin.write(command + '\n')
        self.p.stdin.flush()

    def wait(self, prefix):
        result = []
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('engine watchdog expired; game is not a training result')
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty as e:
                raise TimeoutError('engine watchdog expired; game is not a training result') from e
            if line is None:
                raise RuntimeError(f'engine exited with {self.p.poll()}')
            if line.startswith('info string '):
                raise RuntimeError(line)
            result.append(line)
            if line.startswith(prefix):
                return result

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()


def run(args):
    if min(args.nodes, args.games, args.hash_mb, args.watchdog_seconds) <= 0:
        raise ValueError('nodes, games, hash and watchdog must be positive')
    executable = args.engine.resolve(strict=True)
    nnue = args.nnue.resolve(strict=True) if args.nnue else None
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema='momoku-node-selfplay-v1', script_sha256=sha(__file__), engine=str(executable),
        engine_sha256=sha(executable), nnue=str(nnue) if nnue else None,
        nnue_sha256=sha(nnue) if nnue else None, nodes_per_move=args.nodes,
        threads=1, hash_mb=args.hash_mb, seed=args.seed, games=args.games,
        board_size=15, rule='freestyle', watchdog_seconds=args.watchdog_seconds,
        status='running', opening='center plus two seeded distinct cells in central 5x5')
    bridge = executable.parent / 'momoku_rapfi.dll'
    if bridge.exists():
        metadata['bridge_sha256'] = sha(bridge)
    manifest = args.output / 'manifest.json'
    def save():
        manifest.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save()
    rng = random.Random(args.seed)
    engine = None
    try:
        with (args.output / 'stderr.log').open('w', encoding='utf-8') as log, (args.output / 'games.jsonl').open('w', encoding='utf-8') as out:
            engine = Engine(executable, log, args.watchdog_seconds)
            engine.send('uci')
            engine.wait('uciok')
            engine.send('setoption name Threads value 1')
            engine.send(f'setoption name Hash value {args.hash_mb}')
            if nnue:
                engine.send(f'setoption name NNUEFile value {nnue}')
            engine.send('isready')
            engine.wait('readyok')
            for game_id in range(args.games):
                engine.send('ucinewgame')
                engine.send('isready')
                engine.wait('readyok')
                cells = [(x,y) for x in range(5,10) for y in range(5,10) if (x,y)!=(7,7)]
                moves = [(7,7)] + rng.sample(cells, 2)
                opening = moves.copy()
                samples = []
                winner = None
                while len(moves) < 225:
                    engine.send('position startpos moves ' + ' '.join(f'{x},{y}' for x,y in moves))
                    engine.send(f'go nodes {args.nodes}')
                    lines = engine.wait('bestmove ')
                    fields = lines[-1].split()
                    move = tuple(map(int, fields[1].split(',')))
                    if len(move)!=2 or not all(0<=c<15 for c in move) or move in moves:
                        raise RuntimeError(f'illegal bestmove: {fields}')
                    nodes = None
                    score = None
                    for line in lines:
                        words = line.split()
                        if 'nodes' in words: nodes = int(words[words.index('nodes')+1])
                        if 'cp' in words: score = int(words[words.index('cp')+1])
                    if nodes is None or nodes > args.nodes:
                        raise RuntimeError(f'node budget violated: {nodes} > {args.nodes}')
                    samples.append(dict(ply=len(moves), move=move, nodes=nodes, score_cp=score))
                    moves.append(move)
                    if won(moves):
                        winner = 'black' if len(moves)%2 else 'white'
                        break
                out.write(json.dumps(dict(game_id=game_id, opening=opening, moves=moves,
                    samples=samples, winner=winner, result='win' if winner else 'draw'))+'\n')
                out.flush()
                print(f'game {game_id}: {winner or "draw"}, {len(moves)} plies', flush=True)
        metadata['status'] = 'complete'
    except BaseException as e:
        metadata.update(status='failed', error=str(e))
        raise
    finally:
        if engine: engine.close()
        save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--nnue', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--nodes', type=int, default=10000)
    p.add_argument('--games', type=int, default=1)
    p.add_argument('--seed', type=int, default=20261107)
    p.add_argument('--hash-mb', type=int, default=64)
    p.add_argument('--watchdog-seconds', type=float, default=300)
    run(p.parse_args())
