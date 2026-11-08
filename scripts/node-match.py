"""Calibrate per-engine one-second node budgets, then play a color-paired match."""
from __future__ import annotations
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

spec = importlib.util.spec_from_file_location('selfplay', Path(__file__).with_name('node-selfplay.py'))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def start(executable, weights, log, cpu_mask):
    engine = sp.Engine(executable, log, 120)
    try:
        if os.name == 'nt':
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            kernel.SetProcessAffinityMask.restype = ctypes.c_int
            if not kernel.SetProcessAffinityMask(int(engine.p._handle), cpu_mask):
                raise ctypes.WinError(ctypes.get_last_error())
        engine.send('uci')
        engine.wait('uciok')
        engine.send('setoption name Threads value 1')
        engine.send('setoption name Hash value 64')
        if weights:
            engine.send(f'setoption name NNUEFile value {weights}')
        engine.send('isready')
        engine.wait('readyok')
        return engine
    except BaseException:
        engine.close()
        raise


def clear(engine):
    engine.send('ucinewgame')
    engine.send('isready')
    engine.wait('readyok')


def search(engine, moves, limit):
    engine.send('position startpos moves ' + ' '.join(f'{x},{y}' for x,y in moves))
    before = time.monotonic()
    engine.send('go ' + limit)
    lines = engine.wait('bestmove ')
    elapsed = time.monotonic()-before
    result = dict(elapsed_seconds=elapsed, nodes=None, score_cp=None, depth=None)
    for line in lines:
        words = line.split()
        for key, token in (('nodes','nodes'), ('score_cp','cp'), ('depth','depth')):
            if token in words:
                result[key] = int(words[words.index(token)+1])
    result['move'] = tuple(map(int, lines[-1].split()[1].split(',')))
    if len(result['move']) != 2 or any(not 0 <= c < 15 for c in result['move']) or result['move'] in moves:
        raise RuntimeError(f'illegal move: {result}')
    return result


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    engines = dict(classical=a.classical.resolve(strict=True), nnue=a.nnue.resolve(strict=True))
    weights = a.weights.resolve(strict=True)
    opening_file = a.openings.resolve(strict=True)
    openings = json.loads(opening_file.read_text(encoding='utf-8'))['openings']
    for o in openings:
        o['coordinates'] = [tuple(map(int, m.split(','))) for m in o['moves']]
    positions = [o['coordinates'] for o in openings]
    # Fixed, non-terminal middlegames shared by both engines; selected before calibration.
    middle = [(7,7),(8,8),(6,7),(8,7),(7,6),(9,8),(6,6),(9,7),(7,8),(8,6)]
    positions += [middle[:n] for n in (4, 6, 10)]
    meta = dict(schema='momoku-node-match-v1', status='running', threads=1, hash_mb=64,
        cpu_mask=a.cpu_mask, calibration_movetime_ms=1000, calibration_repeats=2,
        budget_method='median nodes of calibration searches lasting >=0.8 seconds; rounded to 1000',
        script_sha256=sp.sha(__file__), helper_sha256=sp.sha(Path(sp.__file__)),
        engines={k:dict(path=str(v), sha256=sp.sha(v)) for k,v in engines.items()},
        weights=dict(path=str(weights),sha256=sp.sha(weights)),
        dll_sha256=sp.sha(engines['nnue'].parent/'momoku_rapfi.dll'),
        openings_sha256=sp.sha(opening_file), openings=openings, calibration_positions=positions,
        planned_games=2*len(openings), calibration=[], budgets={})
    save(a.output/'manifest.json', meta)
    games=[]
    current=[]
    try:
        with (a.output/'stderr.log').open('w',encoding='utf-8') as log:
            for name, executable in engines.items():
                engine = start(executable, weights if name=='nnue' else None, log, a.cpu_mask)
                current=[engine]
                # Warm model/OS caches without retaining search state.
                clear(engine)
                search(engine, middle[:4], 'nodes 1000')
                for repeat in range(2):
                    for index, moves in enumerate(positions):
                        clear(engine)
                        row=search(engine,moves,'movetime 1000')
                        row.update(engine=name,repeat=repeat,position=index)
                        meta['calibration'].append(row)
                samples=[r['nodes'] for r in meta['calibration'] if r['engine']==name and r['elapsed_seconds']>=0.8]
                if len(samples)<4:
                    raise RuntimeError(f'insufficient full-length calibration samples for {name}')
                meta['budgets'][name]=max(1000,round(statistics.median(samples)/1000)*1000)
                engine.close()
                current=[]
                save(a.output/'manifest.json',meta)
                print(f'CALIBRATION {name}: {meta["budgets"][name]} nodes/step from {len(samples)} samples',flush=True)
            with (a.output/'games.jsonl').open('w',encoding='utf-8') as out:
                for opening in openings:
                    for black in ('nnue','classical'):
                        white = 'classical' if black=='nnue' else 'nnue'
                        seats={}
                        for name, executable in engines.items():
                            engine=start(executable,weights if name=='nnue' else None,log,a.cpu_mask)
                            current.append(engine)
                            clear(engine)
                            seats[name]=engine
                        moves=opening['coordinates'].copy()
                        game=dict(game_id=len(games),opening_id=opening['id'],opening=moves.copy(),
                            black=black,white=white,samples=[])
                        print(f'GAME {len(games)+1}/{meta["planned_games"]} {opening["id"]} black={black}',flush=True)
                        winner=None
                        while len(moves)<225:
                            name=black if len(moves)%2==0 else white
                            row=search(seats[name],moves,f'nodes {meta["budgets"][name]}')
                            if row['nodes'] is None or row['nodes']>meta['budgets'][name]:
                                raise RuntimeError('node limit exceeded')
                            row.update(ply=len(moves),engine=name)
                            moves.append(row['move'])
                            game['samples'].append(row)
                            if sp.won(moves):
                                winner=name
                                break
                            if len(moves)%10==0:
                                print(f'  ply {len(moves)}; last {name} {row["elapsed_seconds"]:.2f}s',flush=True)
                        game.update(moves=moves,winner=winner,result='win' if winner else 'draw')
                        out.write(json.dumps(game)+'\n')
                        out.flush()
                        games.append(game)
                        for engine in current: engine.close()
                        current=[]
                        w=sum(g['winner']=='nnue' for g in games)
                        l=sum(g['winner']=='classical' for g in games)
                        d=len(games)-w-l
                        print(f'RESULT game {len(games)} winner={winner}; NNUE W/D/L={w}/{d}/{l}',flush=True)
            meta['status']='complete'
    except BaseException as e:
        meta.update(status='failed',error=str(e))
        raise
    finally:
        for engine in current: engine.close()
        save(a.output/'manifest.json',meta)
        w=sum(g['winner']=='nnue' for g in games)
        l=sum(g['winner']=='classical' for g in games)
        summary=dict(completed_games=len(games),nnue_wins=w,draws=len(games)-w-l,classical_wins=l,
            score=(w+(len(games)-w-l)/2)/len(games) if games else None,budgets=meta['budgets'],
            by_opening=[dict(id=o['id'],results=[g['winner'] for g in games if g['opening_id']==o['id']]) for o in openings])
        summary['timings']={}
        for name in engines:
            rows=[s for g in games for s in g['samples'] if s['engine']==name]
            full=[s['elapsed_seconds'] for s in rows if s['nodes']==meta['budgets'].get(name)]
            summary['timings'][name]=dict(moves=len(rows),full_budget_moves=len(full),
                mean_seconds=statistics.mean(s['elapsed_seconds'] for s in rows) if rows else None,
                median_full_budget_seconds=statistics.median(full) if full else None)
        save(a.output/'summary.json',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('classical','nnue','weights','openings','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cpu-mask',type=int,default=16)
    main(p.parse_args())
