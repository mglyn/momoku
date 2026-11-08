"""Single-core same-position NNUE performance audit (run after all builds finish)."""
import ctypes as c
import importlib.util
import json
from pathlib import Path
import queue
import re
import statistics
import subprocess
import time
root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('match',Path(__file__).with_name('node-match.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
out=root/'datasets/nnue-perf-v1'
weights=root/'third_party/rapfi/Networks/mix9svq/mix9svqfreestyle_bsmix.bin.lz4'
folders=dict(old=out/'old',sse=root/'momoku/build/nnue/release',avx2=root/'momoku/build/nnue/AVX2/release',avx512=root/'momoku/build/nnue/AVX512/release')
positions=[]
for split in ('tune','validation'):
 for o in json.loads((root/f'datasets/nnue-calibration-v2-screen/openings-{split}.json').read_text(encoding='utf-8'))['openings']:
  positions.append([tuple(map(int,v.split(','))) for v in o['moves']])
result=dict(threads=1,hash_mb=64,cpu_mask=16,positions=positions,weights_sha256=m.sp.sha(weights),micro=[],search=[],rapfi=[])
probe=root/'.tmp/nnue-perf/build/Release/probe.exe'
for repeat in range(3):
 for name,folder in folders.items():
  text=subprocess.check_output([str(probe),str(folder/'momoku_rapfi.dll'),str(weights)],text=True)
  result['micro'].append(dict(repeat=repeat,variant=name,output=text))
  print(name,text.strip().replace('\n','; '),flush=True)
with (out/'stderr.log').open('w') as log:
 for repeat in range(3):
  for name,folder in folders.items():
   engine=m.start(folder/'momok_0.0.9_nnue_release.exe',weights,log,16)
   try:
    m.search(engine,positions[0],'nodes 1000')
    for i,moves in enumerate(positions):
     m.clear(engine);row=m.search(engine,moves,'nodes 24000');row.update(variant=name,repeat=repeat,position=i)
     row['nps']=row['nodes']/row['elapsed_seconds'];result['search'].append(row)
   finally:engine.close()
   m.save(out/'measurements.json',result)
   print('SEARCH',repeat,name,round(statistics.median(r['nps'] for r in result['search'] if r['variant']==name)),flush=True)
 rapfi=root/'third_party/rapfi/Rapfi/build/perf-avx2/Release/pbrain-rapfi.exe'
 result['rapfi_sha256']=m.sp.sha(rapfi)
 result['config']=(rapfi.parent/'config.toml').read_text()
 for repeat in range(3):
  for i,moves in enumerate(positions):
   e=m.sp.Engine(rapfi,log,30)
   kernel=c.WinDLL('kernel32');kernel.SetProcessAffinityMask.argtypes=[c.c_void_p,c.c_size_t];assert kernel.SetProcessAffinityMask(int(e.p._handle),16)
   try:
    e.send('START 15');initial=e.wait('OK')
    for cmd in ['INFO RULE 0','INFO THREAD_NUM 1','INFO SHOW_DETAIL 2','INFO MAX_NODE 200000','INFO TIMEOUT_TURN 2000000']:e.send(cmd)
    # Warm evaluator before timed search, then restart/clear to a cold TT.
    def board():
     e.send('BOARD')
     for k,(x,y) in enumerate(moves):e.send(f'{x},{y},{1 if k%2==len(moves)%2 else 2}')
     e.send('DONE')
    def readmove():
     lines=[]
     while True:
      line=e.lines.get(timeout=30)
      if line is None or line.startswith('ERROR'):raise RuntimeError(line)
      lines.append(line)
      if re.fullmatch(r'\d+,\d+',line):return lines
    e.send('INFO MAX_NODE 1000');board();readmove()
    e.send('RESTART');e.wait('OK');e.send('INFO MAX_NODE 200000')
    start=time.monotonic();board();lines=readmove();elapsed=time.monotonic()-start
    end=next(l for l in reversed(lines) if l.startswith('MESSAGE Speed '))
    match=re.search(r'Speed ([0-9.]+)([KM]?) .* Node ([0-9.]+)([KM]?)',end)
    def number(n,s):return float(n)*dict(K=1000,M=1000000).get(s,1)
    nps=number(match[1],match[2]);nodes=number(match[3],match[4])
    result['rapfi'].append(dict(repeat=repeat,position=i,nps=nps,nodes_rounded=nodes,elapsed_seconds=elapsed,final=end,protocol=lines))
   finally:e.close()
  m.save(out/'measurements.json',result);print('RAPFI',repeat,round(statistics.median(r['nps'] for r in result['rapfi'])),flush=True)
result['artifacts']={name:dict(exe_sha256=m.sp.sha(folder/'momok_0.0.9_nnue_release.exe'),dll_sha256=m.sp.sha(folder/'momoku_rapfi.dll')) for name,folder in folders.items()}
result['summary']={name:dict(median_nps=statistics.median(r['nps'] for r in result['search'] if r['variant']==name),samples=24) for name in folders}
result['summary']['rapfi_avx2']=dict(median_nps=statistics.median(r['nps'] for r in result['rapfi']),samples=24)
m.save(out/'measurements.json',result);print(json.dumps(result['summary'],indent=2))
