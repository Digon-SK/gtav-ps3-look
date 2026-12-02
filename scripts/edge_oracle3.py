"""Decode with idx = x - h1, verify each triangle against the real mesh, and when a
triangle is wrong recover the true explicit indices from the mesh (cyclic match of the
known slots). Prints every explicit read whose rule-based value disagrees."""
import math
import pickle
import struct
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from edge_search import bitstr  # noqa: E402


def rot_key(t):
    a, b, c = t
    return min((a, b, c), (b, c, a), (c, a, b))


def run(t, verbose=True, maxbad=12):
    comp, ntris = t["comp"], t["nidx"] // 3
    h0, h1, h2 = struct.unpack_from(">3H", comp)
    w = comp[6]
    A = bitstr(comp[8:8 + h2])
    cb = math.ceil(2 * ntris / 8)
    C = bitstr(comp[8 + h2:8 + h2 + cb])
    B = bitstr(comp[8 + h2 + cb:])
    codes = [int(C[i:i + 2], 2) for i in range(0, 2 * ntris, 2)]
    vals = [int(B[i:i + w], 2) for i in range(0, h0 * w, w)]
    truth = {rot_key(x) for x in t["tris"]}
    d = {}
    for tri in t["tris"]:
        for k in range(3):
            d[(tri[k], tri[(k + 1) % 3])] = tri[(k + 2) % 3]
    ai = bi = nxt = 0
    prev = None
    last = []
    bad = []
    for ti, code in enumerate(codes):
        if code == 3 or prev is None:
            slots, xs = [], []
            for _ in range(3):
                f = A[ai]
                ai += 1
                if f == "0":
                    slots.append(("n", nxt))
                    nxt += 1
                else:
                    x = vals[bi]
                    bi += 1
                    slots.append(("x", x))
            guess = tuple(v - h1 if k == "x" else v for k, v in slots)
            if rot_key(guess) not in truth:
                # recover: find truth triangle matching the known (new) slots cyclically
                cands = []
                for tri in t["tris"]:
                    for r in range(3):
                        rt = tri[r:] + tri[:r]
                        if all(k == "x" or rt[i] == v for i, (k, v) in enumerate(slots)):
                            cands.append(rt)
                # prefer candidates whose explicit slots are < nxt
                cands = [c for c in cands if all(k == "n" or c[i] < nxt for i, (k, _v) in enumerate(slots))]
                if len(cands) == 1:
                    fixed = cands[0]
                else:
                    if verbose:
                        print(f"   t{ti}: ambiguous ({len(cands)} candidates), stop")
                    return bad, ti
                for i, (k, v) in enumerate(slots):
                    if k == "x" and fixed[i] != v - h1:
                        bad.append({"t": ti, "x": v, "h1": h1, "w": w, "nxt": nxt, "true": fixed[i],
                                    "last": last[-1] if last else None, "slot": i, "kind": "c3",
                                    "lasts": list(last[-4:])})
                tri = fixed
            else:
                tri = guess
            for i, (k, _v) in enumerate(slots):
                if k == "x":
                    last.append(tri[i])
        else:
            p = prev
            a, b = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])][(2, 1, 0)[code]]
            f = A[ai]
            ai += 1
            true_n = d.get((b, a))
            if f == "0":
                n = nxt
                nxt += 1
            else:
                x = vals[bi]
                bi += 1
                n = x - h1
                if true_n is not None and true_n != n:
                    bad.append({"t": ti, "x": x, "h1": h1, "w": w, "nxt": nxt, "true": true_n,
                                "last": last[-1] if last else None, "slot": 2, "kind": "adj",
                                "lasts": list(last[-4:])})
                    n = true_n
                last.append(n)
            tri = (b, a, n)
        prev = tri
        if len(bad) >= maxbad:
            return bad, ti
    return bad, ntris


if __name__ == "__main__":
    T = [t for t in pickle.load(open(sys.argv[1], "rb")) if t["bijective"]]
    for t in sorted(T, key=lambda x: x["nverts"])[:12]:
        print(f"== {t['name']} {t['key']} v{t['nverts']}")
        bad, stop = run(t)
        print(f"   walked to t{stop}/{t['nidx'] // 3}, {len(bad)} disagreements")
        for b in bad:
            print(f"   t{b['t']:3} {b['kind']:3} x={b['x']:4} h1={b['h1']:3} x-h1={b['x'] - b['h1']:4} nxt={b['nxt']:4} "
                  f"true={b['true']:4} last={b['last']} lasts={b['lasts']} nxt-true={b['nxt'] - b['true']}")
