"""Build EDGE index ground truth: PC triangles expressed in PS3 vertex numbering.

Re-extracts the PS3 drawables for the known pairs (needs the resource to decode
positions), matches vertices by position (+normal, +uv tie-break) and stores
for each pair: compressed bytes, nverts, triangles in PS3 numbering (PC order).
"""
import os
import pickle
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_vertex as ev  # noqa: E402
import pair_find          # noqa: E402
import ps3_res            # noqa: E402


def pc_pos(pc):
    k = pc["layout"].index("Position")
    return np.array([[float(x) for x in l.split("   ")[k].split()] for l in pc["verts"]])


def main():
    ps3_arch, ps3_pat, pairs_pkl, out = sys.argv[1:5]
    pairs = pickle.load(open(pairs_pkl, "rb"))
    want = {}
    for p in pairs:
        want.setdefault(p["name"], []).append(p)
    truth = []
    for full, raw, sysf, gfxf in pair_find.ps3_items(ps3_arch, ps3_pat.lower()):
        name = os.path.splitext(os.path.basename(full))[0].lower()
        if name not in want or not full.endswith(".cdr"):
            continue
        r = ps3_res.Res(raw, sysf, gfxf)
        d = ps3_res.drawable(r)
        for p in want[name]:
            li, mi, gi = p["key"]
            g = d["lods"][li][mi]["geoms"][gi]
            g["spu_bytes"] = r.d[g["spu_off"]:g["spu_off"] + g["spu_size"]]
            g["rsx_bytes"] = r.d[g["rsx_off"]:g["rsx_off"] + g["rsx_size"]]
            P3 = np.array(ev.decode_positions(g, r))
            PC = pc_pos(p["pc"])
            dist = np.linalg.norm(PC[:, None, :] - P3[None, :, :], axis=2)
            rs = ev.decode_rsx(g)
            lay = p["pc"]["layout"]
            for aid, tag, w in ((ev.A_UV0, "TexCoord0", 0.05), (ev.A_NORMAL, "Normal", 0.02)):
                if aid in rs and tag in lay:
                    k = lay.index(tag)
                    A = np.array(rs[aid])
                    B = np.array([[float(x) for x in l.split("   ")[k].split()][:A.shape[1]] for l in p["pc"]["verts"]])
                    dist = dist + w * np.linalg.norm(B[:, None, :] - A[None, :, :], axis=2)
            m = dist.argmin(1)
            ok = dist.min(1).max() < 0.05 and len(set(m.tolist())) == len(m)
            idx = p["pc"]["idx"]
            tris = [tuple(int(m[i]) for i in idx[t:t + 3]) for t in range(0, len(idx), 3)]
            truth.append({"name": name, "key": p["key"], "nverts": g["nverts"], "nidx": g["nidx"],
                          "flavor": g["idx_flavor"], "comp": p["ps3"]["idx_bytes"], "tris": tris,
                          "bijective": ok, "maxdist": float(dist.min(1).max()), "pos": P3})
            print(f"{name} {p['key']}: map ok={ok} maxdist={dist.min(1).max():.5f}")
    pickle.dump(truth, open(out, "wb"))


if __name__ == "__main__":
    main()
