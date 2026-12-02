"""Search decoder variants for the EDGE index format against known triangle sets."""
import itertools
import math
import pickle
import struct
import sys


def bitstr(b):
    return "".join(f"{x:08b}" for x in b)


def decode(comp, ntris, V):
    h0, h1, h2 = struct.unpack_from(">3H", comp, 0)
    w = comp[6]
    A = bitstr(comp[8:8 + h2])
    cb = math.ceil(2 * ntris / 8)
    C = bitstr(comp[8 + h2:8 + h2 + cb])
    B = bitstr(comp[8 + h2 + cb:])
    if V["lsb"]:
        A = "".join(bitstr(bytes([x]))[::-1] for x in comp[8:8 + h2])
    codes = [int(C[i:i + 2], 2) for i in range(0, 2 * ntris, 2)]
    if V["code_shift"]:
        codes = [3] + codes[:-1]
    vals = [int(B[i:i + w], 2) for i in range(0, h0 * w, w)]
    st = {"a": 0, "b": 0, "nxt": 0, "last": 0}

    def read():
        f = A[st["a"]]
        st["a"] += 1
        if f == "0":
            v = st["nxt"]
            st["nxt"] += 1
        else:
            x = vals[st["b"]]
            st["b"] += 1
            if V["val"] == "abs":
                v = x
            elif V["val"] == "back":
                v = st["nxt"] - 1 - x
            elif V["val"] == "h1":
                v = x + h1
            else:
                v = st["nxt"] - x
        return v

    out, prev = [], None
    for i in range(ntris):
        code = codes[i]
        if code == 3 or prev is None:
            t = [read(), read(), read()]
            t = tuple(t[k] for k in V["perm3"])
        else:
            p = prev
            edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
            a, b = edges[V["emap"][code]]
            n = read()
            t = {"anb": (a, n, b), "ban": (b, a, n), "nba": (n, b, a), "abn": (a, b, n)}[V["emit"]]
        out.append(t)
        prev = t
    return out


def key(t):
    a, b, c = t
    return min((a, b, c), (b, c, a), (c, a, b))


def score(T, V):
    tot = 0
    exact = 0
    for t in T:
        want = set(key(x) for x in t["tris"])
        try:
            got = [key(x) for x in decode(t["comp"], t["nidx"] // 3, V)]
        except Exception:
            continue
        s = len(set(got) & want) / len(want)
        tot += s
        exact += s == 1.0 and len(got) == len(want)
    return exact, tot / len(T)


if __name__ == "__main__":
    T = [t for t in pickle.load(open(sys.argv[1], "rb")) if t["bijective"]]
    best = []
    for lsb, cs, val, perm3, emap, emit in itertools.product(
            (False, True), (False, True), ("abs", "back", "h1", "back0"),
            list(itertools.permutations(range(3))), list(itertools.permutations(range(3))),
            ("anb", "ban", "nba", "abn")):
        V = {"lsb": lsb, "code_shift": cs, "val": val, "perm3": perm3, "emap": emap, "emit": emit}
        e, s = score(T, V)
        best.append((e, s, V))
    best.sort(key=lambda x: (-x[0], -x[1]))
    for e, s, V in best[:10]:
        print(e, round(s, 3), V)
