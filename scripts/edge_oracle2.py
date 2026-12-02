"""Truth-guided walk of EDGE index streams to collect clean explicit-value samples.

Structure (believed correct): flags A (h0+nverts bits), codes C (2 bits/tri,
0/1/2 -> edge (2,1,0)[code] of previous tri, emit (b, a, n)), values B (w bits).
At every explicit read the true vertex is taken from the real mesh via directed
edges, so the walk stays on track and we can study what x encodes.
"""
import math
import pickle
import struct
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from edge_search import bitstr  # noqa: E402


def walk(t):
    comp, ntris = t["comp"], t["nidx"] // 3
    h0, h1, h2 = struct.unpack_from(">3H", comp, 0)
    w = comp[6]
    A = bitstr(comp[8:8 + h2])
    cb = math.ceil(2 * ntris / 8)
    C = bitstr(comp[8 + h2:8 + h2 + cb])
    B = bitstr(comp[8 + h2 + cb:])
    codes = [int(C[i:i + 2], 2) for i in range(0, 2 * ntris, 2)]
    vals = [int(B[i:i + w], 2) for i in range(0, h0 * w, w)]
    d = {}
    for tri in t["tris"]:
        for k in range(3):
            d[(tri[k], tri[(k + 1) % 3])] = tri[(k + 2) % 3]
    st = {"a": 0, "b": 0, "nxt": 0, "maxv": -1}
    samples = []
    hist = []          # previous resolved explicit indices

    def flag():
        f = A[st["a"]]
        st["a"] += 1
        return f

    prev = None
    for ti, code in enumerate(codes):
        if code == 3 or prev is None:
            fl = [flag() for _ in range(3)]
            xs = []
            slots = []
            for f in fl:
                if f == "0":
                    slots.append(st["nxt"])
                    st["nxt"] += 1
                else:
                    x = vals[st["b"]]
                    st["b"] += 1
                    slots.append(None)
                    xs.append(x)
            # resolve unknown slots with directed edges among known ones
            for _ in range(2):
                for k in range(3):
                    if slots[k] is None:
                        p, q = slots[(k + 1) % 3], slots[(k + 2) % 3]
                        if p is not None and q is not None and (p, q) in d:
                            slots[k] = d[(p, q)]
                        else:
                            prv = slots[(k - 1) % 3]
                            nx = slots[(k + 1) % 3]
                            if prv is not None and nx is None:
                                pass
            xi = 0
            for k in range(3):
                if fl[k] == "1":
                    samples.append({"t": ti, "x": xs[xi], "true": slots[k], "nxt": st["nxt"],
                                    "slot": k, "h1": h1, "w": w, "kind": "c3",
                                    "prev_exp": hist[-1] if hist else None,
                                    "tri": tuple(slots)})
                    if slots[k] is not None:
                        hist.append(slots[k])
                    xi += 1
            if any(s is None for s in slots):
                return samples, ti        # lost track
            tri = tuple(slots)
        else:
            p = prev
            edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
            a, b = edges[(2, 1, 0)[code]]
            true_n = d.get((b, a))
            if flag() == "0":
                n = st["nxt"]
                st["nxt"] += 1
                if true_n is not None and true_n != n:
                    return samples, ti
            else:
                x = vals[st["b"]]
                st["b"] += 1
                samples.append({"t": ti, "x": x, "true": true_n, "nxt": st["nxt"], "slot": 2,
                                "h1": h1, "w": w, "kind": "adj",
                                "prev_exp": hist[-1] if hist else None, "tri": (b, a, true_n)})
                if true_n is None:
                    return samples, ti
                hist.append(true_n)
                n = true_n
            tri = (b, a, n)
        prev = tri
    return samples, ntris


if __name__ == "__main__":
    T = [t for t in pickle.load(open(sys.argv[1], "rb")) if t["bijective"]]
    allsamp = []
    for t in sorted(T, key=lambda x: x["nverts"]):
        s, stop = walk(t)
        allsamp += [dict(x, name=t["name"], key=t["key"]) for x in s]
        print(f"== {t['name']} {t['key']} v{t['nverts']} h1 {t['comp'][3] | (t['comp'][2] << 8)} "
              f"w {t['comp'][6]}: walked {stop}/{t['nidx'] // 3} tris, {len(s)} explicit samples")
        for x in s[:12]:
            if x["true"] is None:
                continue
            print(f"   t{x['t']:3} {x['kind']:3} x={x['x']:4} x-h1={x['x'] - x['h1']:4} nxt={x['nxt']:4} "
                  f"true={x['true']:4} nxt-1-true={x['nxt'] - 1 - x['true']:4} "
                  f"true-prev={(x['true'] - x['prev_exp']) if x['prev_exp'] is not None else '-'}")
    pickle.dump(allsamp, open(sys.argv[2], "wb"))
