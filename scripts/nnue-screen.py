"""Audit NNUE probabilities and freeze engine-screened opening splits before tuning."""
import argparse
import ctypes as c
import importlib.util
import json
import math
from pathlib import Path
import random

root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('match',Path(__file__).with_name('node-match.py'))
match=importlib.util.module_from_spec(spec);spec.loader.exec_module(match)
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
exe=root/'momoku/build/nnue/release/momok_0.0.9_nnue_release.exe'
classic=root/'momoku/build/release/momok_0.0.9_alpha_release.exe'
weights=root/'third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4'
dll=c.CDLL(str(exe.parent/'momoku_rapfi.dll'))
dll.momoku_nnue_create.argtypes=[c.c_char_p,c.c_char_p,c.c_int];dll.momoku_nnue_create.restype=c.c_void_p
dll.momoku_nnue_probe.argtypes=[c.c_void_p,c.POINTER(c.c_int),c.c_int,c.POINTER(c.c_float)];dll.momoku_nnue_probe.restype=c.c_int
dll.momoku_nnue_destroy.argtypes=[c.c_void_p]
error=c.create_string_buffer(1024);handle=dll.momoku_nnue_create(str(weights).encode(),error,1024)
assert handle,error.value

def probe(moves):
    seq=[y*15+x for x,y in moves];wdl=(c.c_float*3)()
    score=dll.momoku_nnue_probe(handle,(c.c_int*len(seq))(*seq),len(seq),wdl)
    probs=list(wdl);p=probs[0]+0.5*probs[1]
    assert all(math.isfinite(v) and 0<=v<=1 for v in probs) and abs(sum(probs)-1)<1e-5
    # Quantized value is truncation toward zero, with Rapfi clipping at extremes.
    if 0.0001<p<0.9999: assert abs(score-200*math.log(p/(1-p)))<1.1,(score,p)
    return dict(score=score,wdl=probs,expected_score=p)

def canonical(moves):
    variants=[]
    for flip in (False,True):
        for rot in range(4):
            stones=[]
            for i,(x,y) in enumerate(moves):
                if flip:x=14-x
                for _ in range(rot):x,y=14-y,x
                stones.append((i%2,x,y))
            variants.append(tuple(sorted(stones)))
    return min(variants)

rng=random.Random(20261108);audit=[]
try:
    threat=[(3,7),(0,0),(4,7),(0,2),(5,7),(0,4),(6,7),(1,0)]
    for moves in [[],threat[:7],threat]:audit.append(dict(moves=moves,**probe(moves)))
    assert audit[1]['expected_score']<0.1 and audit[2]['expected_score']>0.9,audit
    for _ in range(100):
        moves=[(v%15,v//15) for v in rng.sample(range(225),rng.randrange(1,45))]
        audit.append(dict(moves=moves,**probe(moves)))
    match.save(out/'score-audit.json',dict(scale=200,viewpoint='side-to-move',cases=audit,status='passed',
        weights_sha256=match.sp.sha(weights),dll_sha256=match.sp.sha(exe.parent/'momoku_rapfi.dll')))
    print('SCORE AUDIT passed: WDL normalization, 200-logit conversion, tactical score signs',flush=True)
    selected=[];seen=set();attempts=[]
    with (out/'screen-stderr.log').open('w') as log:
        engines=[]
        try:
            engines=[match.start(classic,None,log,16),match.start(exe,weights,log,16)]
            for attempt in range(4000):
                moves=[(7,7)]
                for _ in range(5):
                    choices=[(x,y) for x in range(4,11) for y in range(4,11) if (x,y) not in moves and min(max(abs(x-a),abs(y-b)) for a,b in moves)<=2]
                    moves.append(rng.choice(choices))
                key=canonical(moves)
                if key in seen:continue
                seen.add(key)
                raw=probe(moves)
                if abs(raw['score'])>40:continue
                record=dict(attempt=attempt,moves=moves,raw=raw,checks=[])
                ok=True
                for engine, profile, nodes, threshold in [(engines[0],0,500000,150),(engines[1],0,12000,80),(engines[1],2,24000,80)]:
                    if engine is engines[1]: engine.send(f'setoption name NNUEPruning value {profile}')
                    match.clear(engine)
                    row=match.search(engine,moves,f'nodes {nodes}')
                    record['checks'].append(dict(profile=profile,**row))
                    if row['score_cp'] is None or abs(row['score_cp'])>threshold or (row['depth'] or 0)<4:
                        ok=False;break
                record['accepted']=ok;attempts.append(record)
                match.save(out/'opening-screen.json',attempts)
                if ok:
                    selected.append(dict(id=f'screened-six-{attempt:04}',name=f'Screened six-stone {attempt}',moves=[f'{x},{y}' for x,y in moves],screen=record))
                    print(f'OPENING {len(selected)}/8 at candidate {attempt}: {[x["score_cp"] for x in record["checks"]]}',flush=True)
                if len(selected)==8:break
            assert len(selected)==8,'insufficient screened openings; do not loosen thresholds after seeing matches'
        finally:
            for engine in engines:engine.close()
    # Freeze split before comparing candidate policies; one representative per D4 board orbit.
    for split,items in [('tune',selected[:4]),('validation',selected[4:])]:
        match.save(out/f'openings-{split}.json',dict(schema='momolab-opening-set-v1',board_size=15,coordinate_system='gomocup-zero-based',
            id=f'nnue-screened-{split}-v2',name=f'NNUE screened {split}',classification='engine-screened-balanced',
            description='Six-stone candidates screened by classical + legacy NNUE + no-forward-pruning NNUE; not proven balanced.',openings=items))
    print('Frozen 4 tuning + 4 held-out openings',flush=True)
finally:dll.momoku_nnue_destroy(handle)
