"""Frozen-split NNUE search ablations. Run tune, then validation explicitly."""
import argparse
import importlib.util
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--phase',choices=['tune','validate'],required=True);p.add_argument('--output');p.add_argument('--baseline-only',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2];dataset=a.dataset.resolve()
spec=importlib.util.spec_from_file_location('match',Path(__file__).with_name('node-match.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
exe=root/'momoku/build/nnue/release/momok_0.0.9_nnue_release.exe';classic=root/'momoku/build/release/momok_0.0.9_alpha_release.exe';weights=root/'third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4'
profiles=dict(legacy=(0,100),guarded=(1,100),scaled=(0,192),guarded_scaled=(1,192))
out=dataset/(a.output or a.phase);out.mkdir(exist_ok=False)
opening_path=dataset/('openings-tune.json' if a.phase=='tune' else 'openings-validation.json')
openings=json.loads(opening_path.read_text(encoding='utf-8'))['openings']
if a.phase=='tune':comparisons=[(name,'legacy') for name in ('guarded','scaled','guarded_scaled')];budget=3000
else:
    selection='legacy' if a.baseline_only else json.loads((dataset/'tune/summary.json').read_text())['selected']
    comparisons=[(selection,'legacy'),(selection,'classical')] if selection!='legacy' else [('legacy','classical')]
    budget=12000
metadata=dict(phase=a.phase,budget=budget,classical_budget=1377000,profiles=profiles,comparisons=comparisons,
    exe_sha256=m.sp.sha(exe),classic_sha256=m.sp.sha(classic),dll_sha256=m.sp.sha(exe.parent/'momoku_rapfi.dll'),
    weights_sha256=m.sp.sha(weights),opening_sha256=m.sp.sha(opening_path),script_sha256=m.sp.sha(__file__),
    status='running',threads=1,hash_mb=64,cpu_mask=16)
m.save(out/'manifest.json',metadata)
games=[];active=[]
def summary():
    result={}
    for candidate,opponent in comparisons:
        rows=[g for g in games if g['candidate']==candidate and g['opponent']==opponent]
        w=sum(g['winner']==candidate for g in rows);l=sum(g['winner']==opponent for g in rows);d=len(rows)-w-l
        result[candidate+' vs '+opponent]=dict(wins=w,draws=d,losses=l,score=(w+d*.5)/len(rows) if rows else 0)
    chosen='legacy'
    if a.phase=='tune' and len(games)==24:
        best=max(comparisons,key=lambda pair:result[pair[0]+' vs '+pair[1]]['score'])[0]
        if result[best+' vs legacy']['score']>.5:chosen=best
    m.save(out/'summary.json',dict(completed_games=len(games),results=result,selected=chosen if a.phase=='tune' else selection))
try:
    with (out/'stderr.log').open('w') as log,(out/'games.jsonl').open('w') as fout:
        for candidate,opponent in comparisons:
            for opening in openings:
                for black,white in ((candidate,opponent),(opponent,candidate)):
                    seats={}
                    for name in (candidate,opponent):
                        e=m.start(classic if name=='classical' else exe,None if name=='classical' else weights,log,16);active.append(e)
                        if name!='classical':
                            profile,scale=profiles[name]
                            e.send(f'setoption name NNUEPruning value {profile}');e.send(f'setoption name NNUEValueScale value {scale}')
                        m.clear(e);seats[name]=e
                    moves=[tuple(map(int,x.split(','))) for x in opening['moves']]
                    game=dict(candidate=candidate,opponent=opponent,opening_id=opening['id'],black=black,white=white,opening=moves.copy(),samples=[])
                    winner=None
                    while len(moves)<225:
                        name=black if len(moves)%2==0 else white
                        limit=1377000 if name=='classical' else budget
                        row=m.search(seats[name],moves,f'nodes {limit}')
                        assert row['nodes'] is not None and row['nodes']<=limit
                        row.update(engine=name,ply=len(moves));game['samples'].append(row);moves.append(row['move'])
                        if m.sp.won(moves):winner=name;break
                    game.update(winner=winner,moves=moves)
                    fout.write(json.dumps(game)+'\n');fout.flush();games.append(game)
                    for e in active:e.close()
                    active=[];summary()
                    print(f'{a.phase} {len(games)}: {candidate} vs {opponent}, {opening["id"]}, black={black}, winner={winner}, plies={len(moves)}',flush=True)
    metadata['status']='complete'
except BaseException as err:
    metadata.update(status='failed',error=str(err));raise
finally:
    for e in active:e.close()
    summary();m.save(out/'manifest.json',metadata)
