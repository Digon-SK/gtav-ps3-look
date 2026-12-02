"""PS3 look fix-ups applied after data_port.py, on <out>/update/common/data.

1. visualsettings: the PS3 build reads `<key>.ps3` overrides; the PC engine ignores
   them, so copy each override onto the base key(s) PC reads (HD and SD variants).
2. timecycle: PS3 has no lens-artefact shader at all; PC's lens artefacts (flares and
   glare over the bloom) are switched off by zeroing their timecycle intensity.

Usage: python -I data_ps3_fixups.py <ps3_data_dir> <out_dir>
"""
import glob
import os
import re
import sys


def fix_visualsettings(ps3_path, path, log):
    overrides = {}
    for line in open(ps3_path, encoding="latin1"):
        parts = line.split("#")[0].split()
        if len(parts) >= 2 and parts[0].lower().endswith(".ps3"):
            overrides[parts[0][:-4]] = parts[1]
    text = open(path, encoding="latin1").read()
    for base, val in overrides.items():
        keys = {base}
        if base.endswith((".SD", ".HD")):
            keys |= {base[:-3] + ".SD", base[:-3] + ".HD"}
        for k in keys:
            rx = re.compile(r"^(" + re.escape(k) + r"[ \t]+)(\S+)", re.M)
            text, n = rx.subn(lambda m: m.group(1) + val, text)
            log.append(f"visualsettings {k} = {val} (from {base}.ps3)" if n else f"visualsettings {k}: not present")
    open(path, "w", encoding="latin1", newline="").write(text)


def fix_timecycle(tc_dir, log):
    rx = re.compile(r"(<lens_artefacts_intensity>)([^<]*)(</lens_artefacts_intensity>)")
    for f in sorted(glob.glob(os.path.join(tc_dir, "*.xml"))):
        text = open(f, encoding="utf-8").read()
        new, n = rx.subn(lambda m: m.group(1) + " ".join("0.0000" for _ in m.group(2).split())
                         + m.group(3), text)
        # timecycle modifiers: <lens_artefacts_intensity>v1 v2</...> handled by the same rx
        if n:
            open(f, "w", encoding="utf-8", newline="").write(new)
            log.append(f"{os.path.basename(f)}: lens_artefacts_intensity zeroed in {n} places")


def main():
    ps3, out = sys.argv[1], sys.argv[2]
    data = os.path.join(out, "update", "common", "data")
    log = []
    fix_visualsettings(os.path.join(ps3, "visualsettings.dat"), os.path.join(data, "visualsettings.dat"), log)
    fix_timecycle(os.path.join(data, "timecycle"), log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
