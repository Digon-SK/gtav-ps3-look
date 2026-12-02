"""Build a modded copy of a PC RPF with some top-level binary files replaced.

Usage:
  python -I pack_rpf.py <keys.npz> <original.rpf> <dest.rpf> <archive_dir>=<local_dir> [...]

Every <local_dir>/*.fxc whose name exists in <archive_dir> inside the archive
replaces that entry. The original archive is only read. The destination gets:
  * the original bytes,
  * new file data appended (raw-deflate compressed, unencrypted, 512-aligned),
  * an unencrypted (OPEN, OpenIV-style) TOC with the patched entries.
Afterwards every replaced entry is read back and compared byte-for-byte.
"""
import os
import shutil
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_rpf  # noqa: E402

ENC_OPEN = 0x4E45504F


def main():
    keys_path, src, dst = sys.argv[1:4]
    maps = [a.split("=", 1) for a in sys.argv[4:]]
    keys = pc_rpf.Keys(None, None, keys_path)
    if os.path.abspath(src).lower() == os.path.abspath(dst).lower():
        raise SystemExit("refusing to overwrite the original archive")
    with open(src, "rb") as f:
        rpf = pc_rpf.Rpf(f, 0, os.path.getsize(src), os.path.basename(src).lower(), keys)
        n = len(rpf.raw)
    by_path = {e.path.lower(): e for e in rpf.entries}

    todo = []
    for arch_dir, local in maps:
        arch_dir = arch_dir.strip("/").lower()
        for root, _dirs, files in os.walk(local):
            for fn in sorted(files):
                if fn.startswith("_"):
                    continue
                rel = os.path.relpath(os.path.join(root, fn), local).replace(os.sep, "/").lower()
                key = f"{arch_dir}/{rel}" if arch_dir else rel
                ent = by_path.get(key)
                if ent is None or ent.resource:
                    print(f"  skip {key}: not a binary entry in the archive")
                    continue
                todo.append((ent, open(os.path.join(root, fn), "rb").read()))
    print(f"{len(todo)} entries to replace")

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    raw = list(rpf.raw)
    with open(tmp, "r+b") as out:
        out.seek(0, 2)
        end = out.tell()
        block = (end + 511) // 512
        for ent, data in todo:
            comp = zlib.compressobj(9, zlib.DEFLATED, -15)
            packed = comp.compress(data) + comp.flush()
            if len(packed) > 0xFFFFFF or block > 0xFFFFFF:
                raise SystemExit(f"{ent.path}: too large for RPF7 fields")
            out.seek(block * 512)
            out.write(packed)
            pad = (-len(packed)) % 512
            out.write(b"\0" * pad)
            name_off = struct.unpack_from("<Q", raw[ent.index])[0] & 0xFFFF
            hi = name_off | (len(packed) << 16) | (block << 40)
            raw[ent.index] = struct.pack("<QII", hi, len(data), 0)
            block += (len(packed) + pad) // 512
        toc = b"".join(raw) + rpf.names
        out.seek(0)
        hdr = out.read(16)
        magic, cnt, nlen, _enc = struct.unpack("<4sIII", hdr)
        assert magic == b"7FPR" and cnt == n and nlen == len(rpf.names)
        out.seek(0)
        out.write(struct.pack("<4sIII", magic, cnt, nlen, ENC_OPEN))
        out.write(toc)
    os.replace(tmp, dst)

    # verify
    bad = 0
    with open(dst, "rb") as f:
        chk = pc_rpf.Rpf(f, 0, os.path.getsize(dst), os.path.basename(dst).lower(), keys)
        cby = {e.path.lower(): e for e in chk.entries}
        for ent, data in todo:
            if chk.read(cby[ent.path.lower()]) != data:
                bad += 1
                print(f"  VERIFY FAIL {ent.path}")
        same = 0
        for e in rpf.entries[:200]:
            if e.path.lower() not in {t[0].path.lower() for t in todo} and not e.resource:
                with open(src, "rb") as fo:
                    orig = pc_rpf.Rpf(fo, 0, os.path.getsize(src), os.path.basename(src).lower(), keys)
                    oe = {x.path.lower(): x for x in orig.entries}[e.path.lower()]
                    same += orig.read(oe) == chk.read(cby[e.path.lower()])
                break
    print(f"verified {len(todo) - bad}/{len(todo)} replaced entries; untouched sample ok={bool(same)}")
    print(f"wrote {dst} ({os.path.getsize(dst) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
