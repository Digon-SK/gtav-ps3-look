"""Find PS3/PC geometry pairs with identical vertex and index counts (known-plaintext for EDGE).

Usage: python -I pair_find.py <ps3 archive> <ps3 glob> <pc archive> <pc glob> <workdir>
Writes <workdir>/pairs.pkl: list of dicts {name, lod, model, geom, ps3: geometry dict + raw blobs,
pc_indices, pc_vertices(text lines), pc_layout}
"""
import fnmatch
import os
import pickle
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_rpf    # noqa: E402
import ps3_res   # noqa: E402
import rpf7_ps3  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CW = os.path.join(ROOT, "tools", "cwtool", "bin", "cwtool.exe")


def ps3_items(arch, pat):
    key = bytes.fromhex(open(os.path.join(ROOT, "work", "rpf_key_ps3.txt")).read().strip())
    f = open(arch, "rb")
    root = rpf7_ps3.Rpf(f, 0, key, os.path.basename(arch))
    for rpf, ent, full in rpf7_ps3.walk(root):
        if ent.resource and fnmatch.fnmatch(full.lower(), pat):
            sysf, gfxf = struct.unpack(">II", ent.raw[8:16])
            yield full, rpf.read(ent), sysf, gfxf


def pc_items(arch, pat, workdir):
    keys = pc_rpf.Keys(None, None, os.path.join(ROOT, "work", "pc_keys.npz"))
    root = pc_rpf.open_archive(arch, keys)
    for rpf, ent, full in pc_rpf.walk(root):
        if ent.resource and fnmatch.fnmatch(full.lower(), pat):
            p = os.path.join(workdir, "pc", ent.name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(rpf.read(ent))
            xd = os.path.join(workdir, "pcxml")
            subprocess.run([CW, "export", p, xd], capture_output=True)
            x = os.path.join(xd, ent.name + ".xml")
            if os.path.exists(x):
                yield full, x


def pc_geoms(xml_path):
    root = ET.parse(xml_path).getroot()
    out = {}
    for li, tag in enumerate(("DrawableModelsHigh", "DrawableModelsMedium", "DrawableModelsLow",
                              "DrawableModelsVeryLow")):
        m = root.find(tag)
        if m is None:
            continue
        for mi, item in enumerate(m):
            for gi, g in enumerate(item.find("Geometries")):
                vb = g.find("VertexBuffer")
                data = (vb.find("Data") if vb.find("Data") is not None else vb.find("Data1")).text
                verts = [l.strip() for l in data.strip().splitlines()]
                idx = [int(x) for x in g.find("IndexBuffer/Data").text.split()]
                out[(li, mi, gi)] = {"verts": verts, "idx": idx, "layout": [c.tag for c in vb.find("Layout")]}
    return out


def main():
    ps3_arch, ps3_pat, pc_arch, pc_pat, workdir = sys.argv[1:6]
    os.makedirs(workdir, exist_ok=True)
    pcs = {}
    for full, x in pc_items(pc_arch, pc_pat.lower(), workdir):
        pcs[os.path.splitext(os.path.basename(full))[0].lower()] = pc_geoms(x)
    pairs = []
    for full, raw, sysf, gfxf in ps3_items(ps3_arch, ps3_pat.lower()):
        name = os.path.splitext(os.path.basename(full))[0].lower()
        if name not in pcs or not full.endswith(".cdr"):
            continue
        r = ps3_res.Res(raw, sysf, gfxf)
        d = ps3_res.drawable(r)
        for li, models in enumerate(d["lods"]):
            for mi, m in enumerate(models):
                for gi, g in enumerate(m["geoms"]):
                    pc = pcs[name].get((li, mi, gi))
                    tag = "MATCH" if pc and len(pc["verts"]) == g["nverts"] and len(pc["idx"]) == g["nidx"] else ""
                    print(f"{name} L{li}M{mi}G{gi}: ps3 {g['nverts']}v/{g['nidx']}i  "
                          f"pc {len(pc['verts']) if pc else '-'}v/{len(pc['idx']) if pc else '-'}i {tag}")
                    if tag:
                        g = dict(g)
                        g["idx_bytes"] = r.d[g["idx_off"]:g["idx_off"] + g["idx_size"]]
                        g["spu_bytes"] = r.d[g["spu_off"]:g["spu_off"] + g["spu_size"]] if g["spu_off"] else b""
                        g["rsx_bytes"] = r.d[g["rsx_off"]:g["rsx_off"] + g["rsx_size"]] if g["rsx_off"] else b""
                        pairs.append({"name": name, "key": (li, mi, gi), "ps3": g, "pc": pc})
    pickle.dump(pairs, open(os.path.join(workdir, "pairs.pkl"), "wb"))
    print(f"{len(pairs)} matching geometries")


if __name__ == "__main__":
    main()
