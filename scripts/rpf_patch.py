"""Rebuild GTA V PC RPF7 archives (OPEN / OpenIV style) with replaced entries, including
entries of nested archives. Originals are only read.

patch_bytes(data, name, keys, {inner_path: new_bytes}) -> new archive bytes
  * resources: new_bytes is a complete RSC7 file (16-byte header + deflate body)
  * binary files (incl. nested .rpf): stored uncompressed
"""
import io
import struct

import pc_rpf

ENC_OPEN = 0x4E45504F


def _rsc_flags(blob):
    magic, ver, sysf, gfxf = struct.unpack_from("<4I", blob, 0)
    if magic != 0x37435352:
        raise ValueError("not an RSC7 resource")
    return sysf, gfxf


def patch_bytes(data, name, keys, repl, size=None):
    f = io.BytesIO(data)
    rpf = pc_rpf.Rpf(f, 0, size if size is not None else len(data), name.lower(), keys)
    by = {e.path.lower(): e for e in rpf.entries}
    # an OPEN archive should not carry per-entry NG encryption: store those decrypted
    repl = dict(repl)
    for e in rpf.entries:
        if not e.resource and e.encrypted and e.path.lower() not in {k.lower() for k in repl}:
            repl[e.path] = rpf.read(e)
    out = bytearray(data)
    end = (len(out) + 511) // 512 * 512
    out.extend(b"\0" * (end - len(out)))
    raw = list(rpf.raw)
    done = []
    for path, blob in repl.items():
        e = by.get(path.lower())
        if e is None:
            raise KeyError(f"{path} not in {name}")
        block = len(out) // 512
        out.extend(blob)
        out.extend(b"\0" * ((-len(blob)) % 512))
        name_off = struct.unpack_from("<Q", raw[e.index])[0] & 0xFFFF
        if e.resource:
            sysf, gfxf = _rsc_flags(blob)
            if len(blob) >= 0xFFFFFF:
                raise ValueError(f"{path}: resource too large")
            hi = name_off | (len(blob) << 16) | ((block | 0x800000) << 40)
            raw[e.index] = struct.pack("<QII", hi, sysf, gfxf)
        else:
            hi = name_off | (0 << 16) | (block << 40)
            raw[e.index] = struct.pack("<QII", hi, len(blob), 0)
        done.append(path)
    hdr = struct.pack("<4sIII", b"7FPR", len(raw), len(rpf.names), ENC_OPEN)
    toc = hdr + b"".join(raw) + rpf.names
    out[:len(toc)] = toc
    return bytes(out), done


def patch_file(src, dst, keys, repl_top, nested=None, progress=print):
    """repl_top: {path: bytes} for top-level entries; nested: {nested_rpf_path: {inner: bytes}}."""
    import os
    import shutil
    size = os.path.getsize(src)
    with open(src, "rb") as f:
        rpf = pc_rpf.Rpf(f, 0, size, os.path.basename(src).lower(), keys)
        by = {e.path.lower(): e for e in rpf.entries}
        repl = dict(repl_top)
        for npath, inner in (nested or {}).items():
            e = by[npath.lower()]
            f.seek(e.offset * 512)
            nb = f.read(e.size)
            newb, done = patch_bytes(nb, e.name, keys, inner, size=e.size)
            progress(f"  nested {npath}: {len(done)} entries replaced")
            repl[npath] = newb
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    with open(tmp, "r+b") as out, open(src, "rb") as f:
        rpf = pc_rpf.Rpf(f, 0, size, os.path.basename(src).lower(), keys)
        by = {e.path.lower(): e for e in rpf.entries}
        raw = list(rpf.raw)
        out.seek(0, 2)
        pos = (out.tell() + 511) // 512 * 512
        for path, blob in repl.items():
            e = by[path.lower()]
            out.seek(pos)
            out.write(blob)
            out.write(b"\0" * ((-len(blob)) % 512))
            block = pos // 512
            name_off = struct.unpack_from("<Q", raw[e.index])[0] & 0xFFFF
            if e.resource:
                sysf, gfxf = _rsc_flags(blob)
                raw[e.index] = struct.pack("<QII", name_off | (len(blob) << 16) | ((block | 0x800000) << 40),
                                           sysf, gfxf)
            else:
                raw[e.index] = struct.pack("<QII", name_off | (block << 40), len(blob), 0)
            pos += (len(blob) + 511) // 512 * 512
        out.seek(0)
        out.write(struct.pack("<4sIII", b"7FPR", len(raw), len(rpf.names), ENC_OPEN))
        out.write(b"".join(raw) + rpf.names)
    os.replace(tmp, dst)
