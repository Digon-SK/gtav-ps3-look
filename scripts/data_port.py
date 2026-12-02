"""Port GTA V PS3 visual data (timecycle, visualsettings, weather, clouds, lens
flares, weather particles) onto the PC legacy files.

Usage: python -I data_port.py <ps3_data_dir> <pc_update_data_dir> <pc_common_data_dir> <out_dir>

Policy: the PC file is the template (so PC-only features/keys keep working);
every value that exists on both platforms takes the PS3 value.
Output mirrors archive paths:
  <out>/update/common/data/...   -> update.rpf
  <out>/common/data/...          -> common.rpf
A report of what changed is written to <out>/_data_report.txt.
"""
import copy
import os
import re
import sys
import xml.etree.ElementTree as ET

REPORT = []


def log(s):
    REPORT.append(s)


# ------------------------------------------------------------- timecycle --
VAR_LINE = re.compile(r"^(\s*)<([A-Za-z0-9_]+)>([^<]*)</\2>\s*$")


def _tc_values_ps3(region):
    out = {}
    for m in VAR_LINE.finditer(region):
        pass
    for line in region.splitlines():
        m = VAR_LINE.match(line)
        if m:
            out[m.group(2)] = m.group(3).split()
    return out


def _regions(text):
    return {m.group(1): (m.start(2), m.end(2))
            for m in re.finditer(r'<region name="([^"]+)">(.*?)</region>', text, re.S)}


def port_keyframes(ps3_path, pc_path):
    """w_*.xml / underwater_deep.xml: PS3 has 12 keyframes, PC 13 (13th = wrap of 1st)."""
    p3 = open(ps3_path, encoding="utf-8").read()
    pc = open(pc_path, encoding="utf-8").read()
    r3 = {k: _tc_values_ps3(p3[a:b]) for k, (a, b) in _regions(p3).items()}
    out, pos, changed, total = [], 0, 0, 0
    for name, (a, b) in sorted(_regions(pc).items(), key=lambda x: x[1][0]):
        out.append(pc[pos:a])
        src = r3.get(name, {})
        lines = []
        for line in pc[a:b].split("\n"):
            m = VAR_LINE.match(line)
            if m and m.group(2) in src:
                pcv = m.group(3).split()
                v3 = list(src[m.group(2)])
                if len(pcv) == len(v3) + 1:
                    v3.append(v3[0])
                if len(v3) == len(pcv):
                    total += 1
                    new = f"{m.group(1)}<{m.group(2)}> {' '.join(v3)}</{m.group(2)}>"
                    if [float(x) for x in v3] != [float(x) for x in pcv]:
                        changed += 1
                    line = new
            lines.append(line)
        out.append("\n".join(lines))
        pos = b
    out.append(pc[pos:])
    return "".join(out), changed, total


MOD_RE = re.compile(r'(<modifier name="([^"]+)" numMods=")(\d+)("[^>/]*>)(.*?)(\n\s*</modifier>)', re.S)
MOD_SELF = re.compile(r'(\s*)<modifier name="([^"]+)" numMods="\d+"([^>/]*)/>')


def port_modifiers(ps3_path, pc_path, ps3_vars, pc_vars):
    """timecycle_mods_*.xml: per modifier, the PS3 variable set and values win;
    PC-only variables (features PS3 never had) are kept. PC-only modifiers stay."""
    p3 = open(ps3_path, encoding="utf-8").read()
    pc = open(pc_path, encoding="utf-8").read()
    mods3 = {}
    for m in MOD_RE.finditer(p3):
        body = {}
        for line in m.group(5).splitlines():
            lm = VAR_LINE.match(line)
            if lm:
                body[lm.group(2)] = lm.group(3)
        mods3[m.group(2)] = body
    pc_only_features = pc_vars - ps3_vars
    seen = set()
    stats = {"mods_changed": 0, "mods_kept_pc": 0}

    def repl(m):
        name = m.group(2)
        if name not in mods3:
            stats["mods_kept_pc"] += 1
            return m.group(0)
        seen.add(name)
        src = mods3[name]
        indent = "    "
        lines = []
        for line in m.group(5).splitlines():
            lm = VAR_LINE.match(line)
            if not lm:
                if line.strip():
                    lines.append(line)
                continue
            indent = lm.group(1)
            var = lm.group(2)
            if var in src:
                lines.append(f"{indent}<{var}>{src[var]}</{var}>")
            elif var in pc_only_features:
                lines.append(line)
            # else: PC retuned a PS3-era variable the PS3 modifier never touched -> drop
        have = {VAR_LINE.match(l).group(2) for l in lines if VAR_LINE.match(l)}
        for var, val in src.items():
            if var not in have and var in pc_vars:
                lines.append(f"{indent}<{var}>{val}</{var}>")
        n = sum(1 for l in lines if VAR_LINE.match(l))
        stats["mods_changed"] += 1
        return f"{m.group(1)}{n}{m.group(4)}\n" + "\n".join(lines) + m.group(6)

    out = MOD_RE.sub(repl, pc)

    def repl_self(m):
        name = m.group(2)
        src = mods3.get(name)
        if src is None:
            return m.group(0)
        seen.add(name)
        if not src:
            return m.group(0)
        ind = m.group(1).replace("\n", "")
        lines = [f"{ind}  <{v}>{val}</{v}>" for v, val in src.items() if v in pc_vars]
        stats["mods_changed"] += 1
        return (f'{m.group(1)}<modifier name="{name}" numMods="{len(lines)}"{m.group(3).rstrip()}>\n'
                + "\n".join(lines) + f"\n{ind}</modifier>")

    out = MOD_SELF.sub(repl_self, out)
    for m in MOD_SELF.finditer(p3):
        mods3.setdefault(m.group(2), {})
    return out, stats, len(mods3) - len(seen)


# ---------------------------------------------------------- visualsettings --
KV = re.compile(r"^(\s*)([^#\s][^\s]*)(\s+)(\S.*?)\s*$")


def port_visualsettings(ps3_path, pc_path):
    v3 = {}
    for line in open(ps3_path, encoding="latin1").read().splitlines():
        m = KV.match(line)
        if m:
            v3[m.group(2)] = m.group(4)
    pc_keys = {KV.match(l).group(2) for l in open(pc_path, encoding="latin1").read().splitlines()
               if KV.match(l)}
    # PS3 base key -> PC single-player variant (e.g. distantlights.randomizeSpeed -> .sp)
    for k in list(v3):
        if k not in pc_keys and k + ".sp" in pc_keys and k + ".sp" not in v3:
            v3[k + ".sp"] = v3[k]
    # leftover PC dev keys inside the PS3 file: PC already has these under base names
    for k in [k for k in v3 if k.endswith(".win32")]:
        del v3[k]
    out, changed, same, used = [], 0, 0, set()
    for line in open(pc_path, encoding="latin1").read().splitlines():
        m = KV.match(line)
        if m and m.group(2) in v3:
            used.add(m.group(2))
            if v3[m.group(2)] != m.group(4):
                try:
                    eq = float(v3[m.group(2)]) == float(m.group(4))
                except ValueError:
                    eq = False
                if not eq:
                    changed += 1
                    line = f"{m.group(1)}{m.group(2)}{m.group(3)}{v3[m.group(2)]}"
                else:
                    same += 1
            else:
                same += 1
        out.append(line)
    missing = [k for k in v3 if k not in used and k + ".sp" not in used]
    if missing:
        out.append("")
        out.append("# --- PS3-only settings ---")
        for k in missing:
            out.append(f"{k}\t{v3[k]}")
    return "\r\n".join(out) + "\r\n", changed, same, missing


# ------------------------------------------------------- generic XML merge --
KEY_TAGS = ("Name", "mName", "name")


def _key(el):
    for t in KEY_TAGS:
        c = el.find(t)
        if c is not None and c.text and c.text.strip():
            return c.text.strip()
    return el.get("name")


def merge(pc, p3, stats, renames=None):
    renames = renames or {}
    for k, v in p3.attrib.items():
        if k in pc.attrib and pc.attrib[k] != v:
            pc.set(k, v)
            stats["values"] += 1
    if len(p3) == 0 and len(pc) == 0:
        t3, tp = (p3.text or "").strip(), (pc.text or "").strip()
        if t3 and tp and t3 != tp:
            pc.text = p3.text
            stats["values"] += 1
        return
    groups3, groupspc = {}, {}
    for c in p3:
        groups3.setdefault(renames.get(c.tag, c.tag), []).append(c)
    for c in pc:
        groupspc.setdefault(c.tag, []).append(c)
    for tag, items3 in groups3.items():
        itemspc = groupspc.get(tag)
        if not itemspc:
            stats["ps3_only_tags"].add(tag)
            continue
        if len(items3) == 1 and len(itemspc) == 1:
            merge(itemspc[0], items3[0], stats, renames)
            continue
        keyed = all(_key(i) for i in items3) and all(_key(i) for i in itemspc)
        if keyed:
            bykey = {_key(i): i for i in itemspc}
            for i3 in items3:
                tgt = bykey.get(_key(i3))
                if tgt is not None:
                    merge(tgt, i3, stats, renames)
                else:
                    new = copy.deepcopy(itemspc[-1])
                    merge(new, i3, stats, renames)
                    pc.append(new)
                    stats["added"] += 1
        else:
            # unkeyed list: PS3 decides the entries, PC items act as templates
            parent_pos = list(pc).index(itemspc[0])
            for old in itemspc:
                pc.remove(old)
            for n, i3 in enumerate(items3):
                new = copy.deepcopy(itemspc[min(n, len(itemspc) - 1)])
                merge(new, i3, stats, renames)
                pc.insert(parent_pos + n, new)
            if len(items3) != len(itemspc):
                stats["resized"] += 1


def port_xml(ps3_path, pc_path, renames=None, post=None):
    t3 = ET.parse(ps3_path).getroot()
    tree = ET.parse(pc_path)
    stats = {"values": 0, "added": 0, "resized": 0, "ps3_only_tags": set()}
    merge(tree.getroot(), t3, stats, renames)
    if post:
        post(tree.getroot(), t3)
    ET.indent(tree, "  ")
    body = ET.tostring(tree.getroot(), encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n\n' + body + "\n", stats


def rain_oldgen(pc_root, p3_root):
    """PS3 weather particles are plain coloured sprites; PC adds background refraction."""
    rc = p3_root.find("textureRowsColsAnim")
    tgt = pc_root.find("textureRowsColsStartEnd")
    if rc is not None and tgt is not None:
        tgt.set("x", rc.get("x"))
        tgt.set("y", rc.get("y"))
    for tag, val in (("particleColorPercentage", "1.000000"),
                     ("backgroundDistortionVisibilityPercentage", "0.000000"),
                     ("backgroundDistortionAmount", "0.000000")):
        e = pc_root.find(tag)
        if e is not None:
            e.set("value", val)


# ------------------------------------------------------------------- main --
def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main():
    p3, up, cm, out = sys.argv[1:5]
    up_out = os.path.join(out, "update", "common", "data")
    cm_out = os.path.join(out, "common", "data")

    def pc_file(rel):
        for base, dst in ((up, up_out), (cm, cm_out)):
            if os.path.exists(os.path.join(base, rel)):
                return os.path.join(base, rel), os.path.join(dst, rel)
        return None, None

    # timecycle keyframes
    tc_dir = os.path.join(p3, "timecycle")
    ps3_vars = pc_vars = set()
    for fn in sorted(os.listdir(tc_dir)):
        if fn.startswith("w_") or fn.startswith("underwater"):
            src, dst = pc_file(f"timecycle/{fn}")
            if not src:
                log(f"SKIP timecycle/{fn}: no PC file")
                continue
            text, ch, tot = port_keyframes(os.path.join(tc_dir, fn), src)
            write(dst, text)
            log(f"timecycle/{fn}: {ch}/{tot} variables changed to PS3 values")
            if not ps3_vars:
                ps3_vars = {m.group(2) for m in VAR_LINE.finditer(open(os.path.join(tc_dir, fn)).read())} or set()
                ps3_vars = {VAR_LINE.match(l).group(2) for l in open(os.path.join(tc_dir, fn)).read().splitlines()
                            if VAR_LINE.match(l)}
                pc_vars = {VAR_LINE.match(l).group(2) for l in open(src).read().splitlines() if VAR_LINE.match(l)}
    # modifiers
    for fn in sorted(os.listdir(tc_dir)):
        if fn.startswith("timecycle_mods"):
            src, dst = pc_file(f"timecycle/{fn}")
            text, st, ps3_only = port_modifiers(os.path.join(tc_dir, fn), src, ps3_vars, pc_vars)
            write(dst, text)
            log(f"timecycle/{fn}: {st['mods_changed']} modifiers set to PS3, "
                f"{st['mods_kept_pc']} PC-only kept, {ps3_only} PS3-only not present on PC")
    # visualsettings
    src, dst = pc_file("visualsettings.dat")
    text, ch, same, missing = port_visualsettings(os.path.join(p3, "visualsettings.dat"), src)
    write(dst, text)
    log(f"visualsettings.dat: {ch} values changed to PS3, {same} already equal, {len(missing)} PS3-only appended")
    # XML data
    jobs = [("clouds.xml", None, None), ("levels/gta5/weather.xml", None, None)]
    wdir = os.path.join(p3, "levels", "gta5", "weather")
    for fn in sorted(os.listdir(wdir)):
        jobs.append((f"levels/gta5/weather/{fn}", None, rain_oldgen if "_render_" in fn else None))
    for rel, ren, post in jobs:
        src, dst = pc_file(rel)
        if not src:
            log(f"SKIP {rel}: no PC file")
            continue
        text, st = port_xml(os.path.join(p3, rel), src, ren, post)
        write(dst, text)
        log(f"{rel}: {st['values']} values, {st['added']} items added, {st['resized']} lists resized"
            + (f", PS3-only tags ignored: {sorted(st['ps3_only_tags'])}" if st['ps3_only_tags'] else ""))
    # lens flares: PC has one per character (f/m/t) + default; PS3 had one for all
    for variant in ("lensflare.xml", "lensflare_f.xml", "lensflare_m.xml", "lensflare_t.xml"):
        src, dst = pc_file(variant)
        if not src:
            continue
        text, st = port_xml(os.path.join(p3, "lensflare.xml"), src)
        write(dst, text)
        log(f"{variant} <- PS3 lensflare.xml: {st['values']} values, {st['resized']} lists resized")
    log("NOT PORTED: effects/animpostfx.meta (PC uses binary x64/data/effects/animpostfx.ymt); "
        "levels/gta5/water.xml + waterheight.dat (map geometry, PC map differs)")
    write(os.path.join(out, "_data_report.txt"), "\n".join(REPORT) + "\n")
    print("\n".join(REPORT))


if __name__ == "__main__":
    main()
