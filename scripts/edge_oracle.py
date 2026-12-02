"""Infer the meaning of explicit EDGE index values using the known triangle set.

Walk the stream structure (flags, codes) with the best-known variant; whenever an
explicit value is read inside a triangle whose other two vertices are already
resolved, look the triangle up in the truth set to learn the true index.
Prints (x, h1, nxt, true_index, previous explicit index) samples.
"""
import math
import pickle
import struct
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from edge_search import bitstr  # noqa: E402


def run(t, limit=40):
    comp, ntris = t["comp"], t["nidx"] // 3
    h0, h1, h2 = struct.unpack_from(">3H", comp, 0)
    w = comp[6]
    A = bitstr(comp[8:8 + h2])
    cb = math.ceil(2 * ntris / 8)
    C = bitstr(comp[8 + h2:8 + h2 + cb])
    B = bitstr(comp[8 + h2 + cb:])
    codes = [int(C[i:i + 2], 2) for i in range(0, 2 * ntris, 2)]
    vals = [int(B[i:i + w], 2) for i in range(0, h0 * w, w)]
    # index of truth triangles by unordered vertex pair
    pairs = {}
    for tri in t["tris"]:
        s = set(tri)
        for a in tri:
            for b in tri:
                if a < b:
                    pairs.setdefault((a, b), []).append(s)
    ai = bi = nxt = 0
    prev = None
    samples = []
    last_exp = None
    for code in codes:
        if code == 3 or prev is None:
            slots = []
            for _ in range(3):
                f = A[ai]
                ai += 1
                if f == "0":
                    slots.append(("new", nxt))
                    nxt += 1
                else:
                    slots.append(("x", vals[bi]))
                    bi += 1
            known = [v for k, v in slots if k == "new"]
            xs = [v for k, v in slots if k == "x"]
            truth_idx = None
            if len(known) == 2 and len(xs) == 1:
                a, b = sorted(known)
                cands = [s - {a, b} for s in pairs.get((a, b), [])]
                cands = [next(iter(c)) for c in cands if len(c) == 1]
                if len(cands) == 1:
                    truth_idx = cands[0]
            for k, v in slots:
                if k == "x":
                    samples.append((v, h1, nxt, truth_idx, last_exp))
                    last_exp = truth_idx if truth_idx is not None else last_exp
            tri = tuple(v for _k, v in slots)   # unresolved values left as raw x
        else:
            p = prev
            edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
            a, b = edges[(2, 1, 0)[code]]
            f = A[ai]
            ai += 1
            if f == "0":
                n = nxt
                nxt += 1
            else:
                x = vals[bi]
                bi += 1
                cands = [s - {a, b} for s in pairs.get((min(a, b), max(a, b)), [])]
                cands = [next(iter(c)) for c in cands if len(c) == 1]
                ti = None
                if len(cands) >= 1:
                    ti = cands
                samples.append((x, h1, nxt, ti, last_exp))
                n = cands[0] if len(cands) == 1 else x
            tri = (b, a, n)
        prev = tri
    return samples


if __name__ == "__main__":
    T = [t for t in pickle.load(open(sys.argv[1], "rb")) if t["bijective"]]
    for t in T:
        if t["nverts"] < 60:
            continue
        s = run(t)
        good = [x for x in s if isinstance(x[3], int)]
        print(f"== {t['name']} {t['key']} nverts {t['nverts']} h1 {s[0][1] if s else '-'}  resolved {len(good)}/{len(s)}")
        for x, h1, nxt, ti, le in good[:14]:
            print(f"   x={x:4} x-h1={x - h1:4}  nxt={nxt:4} true={ti:4}  nxt-1-true={nxt - 1 - ti:4}  true-prevexp={ti - le if le is not None else '-'}")
