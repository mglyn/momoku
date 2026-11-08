"""Check Rapfi bridge incremental state against full replay, plus input rejection."""
import argparse
import ctypes as c
import random
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--dll', type=Path, required=True)
p.add_argument('--weights', type=Path, required=True)
a = p.parse_args()
dll = c.CDLL(str(a.dll.resolve()))
dll.momoku_nnue_create.argtypes = [c.c_char_p, c.c_char_p, c.c_int]
dll.momoku_nnue_create.restype = c.c_void_p
dll.momoku_nnue_destroy.argtypes = [c.c_void_p]
dll.momoku_nnue_value.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int]
dll.momoku_nnue_value.restype = c.c_int
dll.momoku_nnue_probe.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int, c.POINTER(c.c_float)]
dll.momoku_nnue_probe.restype = c.c_int
error = c.create_string_buffer(1024)
assert not dll.momoku_nnue_create(b'nonexistent-network.bin', error, len(error))
assert error.value
handles = []
try:
    for _ in range(2):
        h = dll.momoku_nnue_create(str(a.weights.resolve()).encode(), error, len(error))
        assert h, error.value
        handles.append(h)
    def value(handle, moves):
        return dll.momoku_nnue_value(handle, (c.c_int * len(moves))(*moves), len(moves))
    rng = random.Random(947)
    sequence = rng.sample(range(225), 70)
    cases = [sequence[:n] for n in range(40)]
    cases += [sequence[:n] for n in range(39, -1, -1)]
    cases += [rng.sample(range(225), rng.randrange(1, 65)) for _ in range(40)]
    for moves in cases:
        actual = value(handles[0], moves)
        value(handles[1], [])
        expected = value(handles[1], moves)
        assert actual == expected, (moves, actual, expected)
        wdl = (c.c_float * 3)()
        score = dll.momoku_nnue_probe(handles[0], (c.c_int * len(moves))(*moves), len(moves), wdl)
        assert score == actual
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in wdl)
        assert abs(sum(wdl)-1) < 1e-5
        probability = wdl[0] + wdl[1]/2
        if 0.0001 < probability < 0.9999:
            assert abs(score - 200*math.log(probability/(1-probability))) < 1.1
    moves = sequence[:20]
    transposed = moves.copy()
    transposed[0], transposed[2] = transposed[2], transposed[0]
    assert value(handles[0], moves) == value(handles[0], transposed)
    print(f'PASS: {len(cases)} incremental/replay cases, transposition, missing model rejection')
finally:
    for h in handles:
        dll.momoku_nnue_destroy(h)
