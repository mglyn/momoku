"""Independent-game diagnostic against existing KataGomo TD1 soft targets (not ground truth)."""
import ctypes as c
import json
import math
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'momotune/src'))
from momotune.katago import load_npz,sha256_file
out=root/'datasets/nnue-calibration-v2-screen'
model=root/'third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4'
dll=c.CDLL(str(root/'momoku/build/nnue/release/momoku_rapfi.dll'))
dll.momoku_nnue_create.argtypes=[c.c_char_p,c.c_char_p,c.c_int];dll.momoku_nnue_create.restype=c.c_void_p
dll.momoku_nnue_probe.argtypes=[c.c_void_p,c.POINTER(c.c_int),c.c_int,c.POINTER(c.c_float)];dll.momoku_nnue_probe.restype=c.c_int
dll.momoku_nnue_destroy.argtypes=[c.c_void_p]
err=c.create_string_buffer(1024);h=dll.momoku_nnue_create(str(model).encode(),err,1024);assert h,err.value
rows=[];seen=set();sources=[]
def terminal(board):
    for y,x in np.argwhere(board):
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            if all(0<=x+k*dx<15 and 0<=y+k*dy<15 and board[y+k*dy,x+k*dx] for k in range(5)):return True
    return False
try:
    for path in sorted((root/'datasets/katagomo-production-1024-v1').rglob('*.npz'))[:80]:
        data=load_npz(path);sources.append(dict(path=str(path),sha256=sha256_file(path)))
        for i in range(len(data.ply)):
            key=tuple(map(int,data.game_hashes[i]))
            if key in seen or not 8<=data.ply[i]<=60 or data.visits[i]<100 or data.row_weight[i]<=0:continue
            own,opp=data.current[i],data.opponent[i];n1,n2=int(own.sum()),int(opp.sum())
            if n1!=n2 and n1+1!=n2:continue
            if terminal(own) or terminal(opp):continue
            black,white=(own,opp) if n1==n2 else (opp,own)
            b=[int(y*15+x) for y,x in np.argwhere(black)];w=[int(y*15+x) for y,x in np.argwhere(white)]
            seq=[]
            for k in range(len(b)):
                seq.append(b[k])
                if k<len(w):seq.append(w[k])
            wdl=(c.c_float*3)();score=dll.momoku_nnue_probe(h,(c.c_int*len(seq))(*seq),len(seq),wdl)
            probability=wdl[0]+.5*wdl[1];target=float(data.wdl[i,0]+.5*data.wdl[i,2])
            rows.append(dict(game_hash=key,ply=int(data.ply[i]),visits=int(data.visits[i]),score=score,p=probability,target=target))
            seen.add(key)
            if len(rows)>=128:break
        if len(rows)>=128:break
    assert len(rows)>=32
    mse=float(np.mean([(r['p']-r['target'])**2 for r in rows]));flipped=float(np.mean([(1-r['p']-r['target'])**2 for r in rows]))
    bins=[]
    for lo,hi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.01)]:
        group=[r for r in rows if lo<=r['p']<hi]
        bins.append(dict(range=[lo,min(hi,1)],n=len(group),prediction=float(np.mean([r['p'] for r in group])) if group else None,teacher=float(np.mean([r['target'] for r in group])) if group else None))
    result=dict(n=len(rows),independent_game_sampling=True,teacher='KataGomo TD1 soft expected score',selection='first eligible row per game, sorted files, ply 8..60, visits>=100, legal counts, no existing five',
        mse_vs_soft_teacher=mse,inverted_mse=flipped,bins=bins,rows=rows,sources=sources,weights_sha256=sha256_file(model),caveat='Teacher agreement diagnostic only; neither calibrated win probability nor unbiased real-game accuracy.')
    (out/'teacher-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('n','mse_vs_soft_teacher','inverted_mse','bins')},indent=2))
finally:dll.momoku_nnue_destroy(h)
