"""Batch-convert PS3 vegetation drawables into PC ydr files, per vegetation archive.

Usage: python -I veg_batch.py <ps3 part0.rpf> <gta dir> <workdir> [archive names, e.g. v_trees v_bush]

For each archive:
  PS3: levels/gta5/props/vegetation/<name>.rpf   (or levels/gta5/generic/procobj.rpf)
  PC : same nested path inside one of x64*.rpf (located automatically)
Writes <workdir>/<name>/out/*.ydr, a report, and <workdir>/plan.json mapping
parent PC archive -> nested archive -> converted files (consumed by veg_pack.py).
"""
import json
import os
import struct
import subprocess
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pair_find  # noqa: E402
import pc_rpf     # noqa: E402
import ps3_veg    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CW = os.path.join(ROOT, "tools", "cwtool", "bin", "cwtool.exe")
FXC = os.path.join(ROOT, "work", "pc_extract", "common", "shaders", "win32_40_final")


def nested_path(name):
    return "levels/gta5/generic/procobj.rpf" if name == "procobj" else f"levels/gta5/props/vegetation/{name}.rpf"


def locate_pc(gta, keys, names, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    want = {nested_path(n): n for n in names}
    found = {}
    for k in "abcdefghijklmnopqrstuvw":
        arch = os.path.join(gta, f"x64{k}.rpf")
        if not os.path.exists(arch):
            continue
        try:
            with open(arch, "rb") as f:
                rpf = pc_rpf.Rpf(f, 0, os.path.getsize(arch), os.path.basename(arch).lower(), keys)
                for e in rpf.entries:
                    if e.path.lower() in want:
                        found[want[e.path.lower()]] = os.path.basename(arch)
        except Exception as ex:  # noqa: BLE001
            print(f"  (skipping {os.path.basename(arch)}: {ex})")
    json.dump(found, open(cache, "w"), indent=1)
    return found


def main():
    part0, gta, work = sys.argv[1:4]
    names = sys.argv[4:] or ["v_trees", "v_bush", "v_cacti", "v_crops", "v_ext_veg", "v_fanpalm",
                             "v_palm", "v_potted", "v_rocks", "v_snow", "procobj"]
    keys = pc_rpf.Keys(None, None, os.path.join(ROOT, "work", "pc_keys.npz"))
    os.makedirs(work, exist_ok=True)
    loc = locate_pc(gta, keys, names, os.path.join(work, "pc_locations.json"))
    plan = json.load(open(os.path.join(work, "plan.json"))) if os.path.exists(os.path.join(work, "plan.json")) else {}
    for name in names:
        if name not in loc:
            print(f"{name}: no PC counterpart found")
            continue
        parent = loc[name]
        wd = os.path.join(work, name)
        pcdir, xmldir, outdir = (os.path.join(wd, x) for x in ("pc", "pcxml", "out"))
        for d in (pcdir, xmldir, outdir):
            os.makedirs(d, exist_ok=True)
        # PC side: extract + export drawables (bounds + layouts)
        arch = os.path.join(gta, parent)
        pc_names = {}
        with open(arch, "rb") as f:
            root = pc_rpf.Rpf(f, 0, os.path.getsize(arch), parent.lower(), keys)
            for rpf, ent, full in pc_rpf.walk(root):
                if not full.lower().startswith(nested_path(name) + "/") or not ent.resource:
                    continue
                if not ent.name.lower().endswith((".ydr", ".yft")):
                    continue
                p = os.path.join(pcdir, ent.name)
                if not os.path.exists(p):
                    open(p, "wb").write(rpf.read(ent))
                pc_names[os.path.splitext(ent.name)[0].lower()] = full[len(nested_path(name)) + 1:]
                x = os.path.join(xmldir, ent.name + ".xml")
                if ent.name.lower().endswith(".ydr") and not os.path.exists(x):
                    subprocess.run([CW, "export", p, xmldir], capture_output=True)
        ps3_veg.learn_layouts([os.path.join(xmldir, x) for x in os.listdir(xmldir) if x.endswith(".xml")])
        ps3_veg.ShaderInfo.cache.clear()
        # PS3 side
        tex = ps3_veg.TexIndex()
        cdrs = []
        for full, raw, sysf, gfxf in pair_find.ps3_items(part0, f"*{nested_path(name)}/*"):
            if full.endswith(".ctd"):
                tex.add(full, raw, sysf, gfxf)
            elif full.endswith(".cdr"):
                cdrs.append((full, raw, sysf, gfxf))
        ok, fail, skipped = [], [], []
        for full, raw, sysf, gfxf in cdrs:
            mname = os.path.splitext(os.path.basename(full))[0]
            inner = pc_names.get(mname.lower())
            if inner is None or not inner.lower().endswith(".ydr"):
                skipped.append(mname)
                continue
            try:
                xml, rep = ps3_veg.convert(mname, raw, sysf, gfxf, os.path.join(xmldir, mname + ".ydr.xml"),
                                           FXC, tex, os.path.join(outdir, mname))
                ydr = os.path.join(outdir, mname + ".ydr")
                r = subprocess.run([CW, "import", xml, ydr], capture_output=True, text=True)
                if r.returncode != 0 or not os.path.exists(ydr):
                    raise RuntimeError((r.stderr or r.stdout)[-300:])
                blob = open(ydr, "rb").read()
                if struct.unpack_from("<I", blob)[0] != 0x37435352:
                    raise RuntimeError("cwtool output has no RSC7 header")
                ok.append({"name": mname, "inner": inner, "file": ydr, "missing_tex": rep["missing_tex"],
                           "geoms": len(rep["lods"])})
            except Exception as ex:  # noqa: BLE001
                fail.append({"name": mname, "error": f"{type(ex).__name__}: {ex}"[:300],
                             "tb": traceback.format_exc()[-600:]})
        json.dump({"ok": ok, "fail": fail, "skipped": skipped}, open(os.path.join(wd, "report.json"), "w"), indent=1)
        plan.setdefault(parent, {})[nested_path(name)] = {o["inner"]: o["file"] for o in ok}
        json.dump(plan, open(os.path.join(work, "plan.json"), "w"), indent=1)
        print(f"{name} (PC {parent}): converted {len(ok)}, failed {len(fail)}, no PC ydr {len(skipped)}", flush=True)
        for fl in fail[:5]:
            print(f"   FAIL {fl['name']}: {fl['error']}")


if __name__ == "__main__":
    main()
