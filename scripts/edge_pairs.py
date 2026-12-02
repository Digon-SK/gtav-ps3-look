"""Inspect PS3/PC known-plaintext pairs: map PS3 vertex order to PC order via UVs,
and express the PC index buffer in PS3 vertex numbering (ground truth for EDGE)."""
import pickle
import struct
import sys

import numpy as np

pairs = pickle.load(open(sys.argv[1], "rb"))


def half(h):
    return float(np.frombuffer(struct.pack("<H", h), dtype=np.float16)[0])


def ps3_uvs(g):
    desc = g["rsx_desc"]
    uv = [a for a in desc["attrs"] if a["id"] == 5]
    if not uv:
        return None
    a = uv[0]
    st = desc["stride"]
    out = []
    for v in range(g["nverts"]):
        o = v * st + a["offset"]
        u, w = struct.unpack_from(">HH", g["rsx_bytes"], o)
        out.append((round(half(u), 3), round(half(w), 3)))
    return out


def pc_uvs(pc):
    lay = pc["layout"]
    if "TexCoord0" not in lay:
        return None
    k = lay.index("TexCoord0")
    out = []
    for line in pc["verts"]:
        grp = line.split("   ")[k].split()
        out.append((round(float(grp[0]), 3), round(float(grp[1]), 3)))
    return out


def mapping(p):
    a, b = ps3_uvs(p["ps3"]), pc_uvs(p["pc"])
    if a is None or b is None:
        return None, None
    same = sum(1 for x, y in zip(a, b) if abs(x[0] - y[0]) < 2e-3 and abs(x[1] - y[1]) < 2e-3)
    return same, len(a)


if __name__ == "__main__":
    for p in sorted(pairs, key=lambda q: q["ps3"]["nidx"]):
        same, n = mapping(p)
        g = p["ps3"]
        print(f"{p['name']} {p['key']}: {g['nverts']}v {g['nidx']}i  idxbytes {g['idx_size']}  "
              f"uv order match {same}/{n}")
