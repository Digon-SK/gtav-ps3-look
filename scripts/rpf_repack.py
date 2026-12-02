"""Compact full repack of a PC RPF7 archive (OPEN/OpenIV style), with optional file overrides.

Every entry is re-serialised sequentially: resources copied raw, binary files stored
raw-deflate compressed (except nested .rpf archives, stored as-is), no per-entry
encryption. Keeps the original entry order and names table, so the TOC layout is the
same as the source. Output size is close to the original Rockstar archive.

Usage: python -I rpf_repack.py <src.rpf> <dst.rpf> [<archive_prefix>=<local_dir> ...]
"""
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc_rpf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENC_OPEN = 0x4E45504F


def overrides(args):
    out = {}
    for a in args:
        prefix, local = a.split("=", 1)
        for root, _d, files in os.walk(local):
            for fn in files:
                if fn.startswith("_"):
                    continue
                rel = os.path.relpath(os.path.join(root, fn), local).replace(os.sep, "/")
                out[f"{prefix.strip('/')}/{rel}".lower()] = open(os.path.join(root, fn), "rb").read()
    return out


def repack(src, dst, ov, keys):
    size = os.path.getsize(src)
    with open(src, "rb") as f, open(dst + ".tmp", "wb") as out:
        rpf = pc_rpf.Rpf(f, 0, size, os.path.basename(src).lower(), keys)
        raw = list(rpf.raw)
        toc_len = 16 + 16 * len(raw) + len(rpf.names)
        pos = (toc_len + 511) // 512 * 512
        out.write(b"\0" * pos)
        used = set()
        for e in sorted(rpf.entries, key=lambda x: x.offset):
            name_off = struct.unpack_from("<Q", raw[e.index])[0] & 0xFFFF
            key = e.path.lower()
            if e.resource:
                f.seek(e.offset * 512)
                blob = f.read(e.stored)
                hi = name_off | (len(blob) << 16) | (((pos // 512) | 0x800000) << 40)
                raw[e.index] = struct.pack("<QII", hi, e.sysf, e.gfxf)
            else:
                data = ov[key] if key in ov else rpf.read(e)
                used.add(key)
                if e.name.lower().endswith(".rpf"):
                    blob, stored = data, 0
                else:
                    c = zlib.compressobj(9, zlib.DEFLATED, -15)
                    blob = c.compress(data) + c.flush()
                    stored = len(blob)
                hi = name_off | (stored << 16) | ((pos // 512) << 40)
                raw[e.index] = struct.pack("<QII", hi, len(data), 0)
            out.write(blob)
            pad = (-len(blob)) % 512
            out.write(b"\0" * pad)
            pos += len(blob) + pad
        missing = [k for k in ov if k not in used]
        if missing:
            raise KeyError(f"override paths not found / not binary: {missing[:5]}")
        out.seek(0)
        out.write(struct.pack("<4sIII", b"7FPR", len(raw), len(rpf.names), ENC_OPEN))
        out.write(b"".join(raw) + rpf.names)
    os.replace(dst + ".tmp", dst)
    # verify every binary entry round-trips
    with open(dst, "rb") as f, open(src, "rb") as fs:
        a = pc_rpf.Rpf(fs, 0, size, os.path.basename(src).lower(), keys)
        b = pc_rpf.Rpf(f, 0, os.path.getsize(dst), os.path.basename(dst).lower(), keys)
        ab = {e.path.lower(): e for e in a.entries}
        bad = 0
        for e in b.entries:
            want = ov.get(e.path.lower())
            if want is None:
                want = a.read(ab[e.path.lower()])
            if b.read(e) != want:
                bad += 1
    print(f"{dst}: {os.path.getsize(dst)} bytes ({os.path.getsize(dst) / 2**30:.3f} GiB), "
          f"{len(ov)} overrides, verify failures {bad}")


if __name__ == "__main__":
    keys = pc_rpf.Keys(None, None, os.path.join(ROOT, "work", "pc_keys.npz"))
    repack(sys.argv[1], sys.argv[2], overrides(sys.argv[3:]), keys)
