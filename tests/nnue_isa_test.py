"""Require identical NNUE scores across DLL ISA variants on a shared position trace."""
import argparse
import ctypes as c
import json
import random
p=argparse.ArgumentParser();p.add_argument('--weights',required=True);p.add_argument('--dll',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args()
loaded=[];report={};rng=random.Random(8147)
cases=[rng.sample(range(225),rng.randrange(0,75)) for _ in range(400)]
try:
 for path in a.dll:
  d=c.CDLL(path);d.momoku_nnue_create.argtypes=[c.c_char_p,c.c_char_p,c.c_int];d.momoku_nnue_create.restype=c.c_void_p
  d.momoku_nnue_destroy.argtypes=[c.c_void_p];d.momoku_nnue_value.argtypes=[c.c_void_p,c.POINTER(c.c_int),c.c_int];d.momoku_nnue_value.restype=c.c_int
  error=c.create_string_buffer(1024);h=d.momoku_nnue_create(a.weights.encode(),error,1024);assert h,error.value;loaded.append((d,h))
  isa='legacy (native feature query unavailable)'
  if hasattr(d,'momoku_nnue_isa'):d.momoku_nnue_isa.restype=c.c_char_p;isa=d.momoku_nnue_isa().decode()
  values=[d.momoku_nnue_value(h,(c.c_int*len(s))(*s),len(s)) for s in cases]
  report[path]=dict(isa=isa,scores=values)
 reference=next(iter(report.values()))['scores']
 for row in report.values():assert row['scores']==reference,row['isa']
 report['status']='passed';report['positions']=len(cases)
 with open(a.output,'w') as f:json.dump(report,f,indent=2)
 print('PASS: 400 identical scores across all DLLs')
 print([r['isa'] for r in report.values() if isinstance(r,dict)])
finally:
 for d,h in loaded:d.momoku_nnue_destroy(h)
