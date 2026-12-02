"""Pack converted vegetation into OpenIV 'mods' copies of the PC x64*.rpf archives.

Usage: python -I veg_pack.py <plan.json> <gta dir> <mods dir>
Each parent archive in the plan is copied to <mods>/<name> with its nested vegetation
archives rebuilt; every replaced file is read back and compared afterwards.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_rpf     # noqa: E402
import rpf_patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    plan_path, gta, mods = sys.argv[1:4]
    plan = json.load(open(plan_path))
    keys = pc_rpf.Keys(None, None, os.path.join(ROOT, "work", "pc_keys.npz"))
    os.makedirs(mods, exist_ok=True)
    for parent, nested in plan.items():
        nested = {k: v for k, v in nested.items() if v}
        if not nested:
            continue
        src, dst = os.path.join(gta, parent), os.path.join(mods, parent)
        if os.path.abspath(src).lower() == os.path.abspath(dst).lower():
            raise SystemExit("refusing to overwrite an original archive")
        inner = {n: {p: open(f, "rb").read() for p, f in files.items()} for n, files in nested.items()}
        print(f"{parent}: {sum(len(v) for v in inner.values())} files in {len(inner)} nested archives", flush=True)
        rpf_patch.patch_file(src, dst, keys, {}, inner)
        # verify
        bad = 0
        with open(dst, "rb") as f:
            root = pc_rpf.Rpf(f, 0, os.path.getsize(dst), parent.lower(), keys)
            by = {e.path.lower(): e for e in root.entries}
            for npath, files in inner.items():
                child = root.child(by[npath.lower()])
                cby = {e.path.lower(): e for e in child.entries}
                for p, blob in files.items():
                    if child.read(cby[p.lower()]) != blob:
                        bad += 1
                        print(f"   VERIFY FAIL {npath}/{p}")
        print(f"   wrote {dst} ({os.path.getsize(dst) / 2**30:.2f} GiB), verify failures: {bad}", flush=True)


if __name__ == "__main__":
    main()
