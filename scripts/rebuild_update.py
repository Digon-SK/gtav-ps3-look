"""Rebuild mods/update/update.rpf and update2.rpf from the ORIGINAL archives:
our replacements + every per-entry NG-encrypted binary stored decrypted (OPEN archives
must not carry NG-encrypted entries). Verifies every replaced/decrypted entry afterwards.

Usage: python -I rebuild_update.py <gta dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_rpf     # noqa: E402
import rpf_patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def local_files(base, prefix):
    out = {}
    for root, _d, files in os.walk(base):
        for fn in files:
            if fn.startswith("_"):
                continue
            rel = os.path.relpath(os.path.join(root, fn), base).replace(os.sep, "/")
            out[f"{prefix}/{rel}".lower()] = open(os.path.join(root, fn), "rb").read()
    return out


def rebuild(src, dst, ours, keys):
    size = os.path.getsize(src)
    repl = {}
    with open(src, "rb") as f:
        rpf = pc_rpf.Rpf(f, 0, size, os.path.basename(src).lower(), keys)
        by = {e.path.lower(): e for e in rpf.entries}
        for p, blob in ours.items():
            if p not in by:
                raise KeyError(p)
            repl[by[p].path] = blob
        dec = 0
        for e in rpf.entries:
            if not e.resource and e.encrypted and e.path.lower() not in ours:
                repl[e.path] = rpf.read(e)
                dec += 1
    print(f"{os.path.basename(src)}: {len(ours)} ported files + {dec} decrypted entries", flush=True)
    rpf_patch.patch_file(src, dst, keys, repl)
    with open(dst, "rb") as f:
        chk = pc_rpf.Rpf(f, 0, os.path.getsize(dst), os.path.basename(dst).lower(), keys)
        cby = {e.path.lower(): e for e in chk.entries}
        bad = sum(1 for p, blob in repl.items() if chk.read(cby[p.lower()]) != blob)
        left = sum(1 for e in chk.entries if not e.resource and e.encrypted)
    print(f"   wrote {dst}: verify failures {bad}, encrypted entries left {left}", flush=True)


def main():
    gta = sys.argv[1]
    keys = pc_rpf.Keys(None, None, os.path.join(ROOT, "work", "pc_keys.npz"))
    upd = local_files(os.path.join(ROOT, "work", "data_out", "update", "common", "data"), "common/data")
    rebuild(os.path.join(gta, "update", "update.rpf"), os.path.join(gta, "mods", "update", "update.rpf"), upd, keys)
    sh = {}
    for q in ("win32_40_final", "win32_40_lq_final"):
        sh.update(local_files(os.path.join(ROOT, "work", "stage", q), f"common/shaders/{q}"))
    rebuild(os.path.join(gta, "update", "update2.rpf"), os.path.join(gta, "mods", "update", "update2.rpf"), sh, keys)


if __name__ == "__main__":
    main()
