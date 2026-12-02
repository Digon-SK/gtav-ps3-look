"""PS3 texture dictionaries (.ctd, grcTextureGCM) -> DDS files + CodeWalker texture XML items."""
import struct
import zlib

import numpy as np

import ps3_res

# CellGcmTexture format (low 5 bits after masking LN/UN flags)
GCM = {0x81: ("B8", 1), 0x82: ("A1R5G5B5", 2), 0x83: ("A4R4G4B4", 2), 0x84: ("R5G6B5", 2),
       0x85: ("A8R8G8B8", 4), 0x86: ("DXT1", 8), 0x87: ("DXT3", 16), 0x88: ("DXT5", 16),
       0x8b: ("G8B8", 2)}
LN, UN = 0x20, 0x40


def textures(r):
    """-> list of dicts (name, fmt, w, h, mips, offset, mip_offsets, raw cell bytes)."""
    d = r.d
    tl = r.ptr(0x18)
    n = r.u16(0x1C)
    out = []
    for k in range(n):
        t = r.ptr(tl + 4 * k)
        fmt_raw = d[t + 8]
        mips = d[t + 9]
        w, h = r.u16(t + 0x10), r.u16(t + 0x12)
        pitch = r.u32(t + 0x18)
        off = r.off(r.u32(t + 0x1C))
        name = r.cstr(r.ptr(t + 0x20))
        fmt = (fmt_raw & ~(LN | UN)) | 0x80
        out.append({"name": name, "fmt_raw": fmt_raw, "fmt": GCM.get(fmt, (f"0x{fmt:02x}", 0))[0],
                    "linear": bool(fmt_raw & LN), "w": w, "h": h, "mips": mips, "offset": off,
                    "pitch": pitch, "remap": r.u32(t + 0xC)})
    return out


def _mip_size(fmt, w, h):
    if fmt.startswith("DXT"):
        bs = 8 if fmt == "DXT1" else 16
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * bs
    bpp = {"B8": 1, "A8R8G8B8": 4, "R5G6B5": 2, "A1R5G5B5": 2, "A4R4G4B4": 2, "G8B8": 2}[fmt]
    return w * h * bpp


def _unswizzle(data, w, h, bpp):
    """RSX swizzled (Morton / Z-order) -> linear."""
    out = bytearray(len(data))

    def morton(x, y):
        z, bit, i = 0, 1, 0
        mx, my = w, h
        while mx > 1 or my > 1:
            if mx > 1:
                z |= ((x >> i) & 1) << (bit - 1)
                bit += 1
                mx >>= 1
            if my > 1:
                z |= ((y >> i) & 1) << (bit - 1)
                bit += 1
                my >>= 1
            i += 1
        return z
    for y in range(h):
        for x in range(w):
            s = morton(x, y) * bpp
            dpos = (y * w + x) * bpp
            out[dpos:dpos + bpp] = data[s:s + bpp]
    return bytes(out)


def level_data(r, t):
    """Concatenated mip chain bytes in D3D (DDS) layout."""
    d = r.d
    fmt, w, h = t["fmt"], t["w"], t["h"]
    pos = t["offset"]
    chunks = []
    for m in range(t["mips"]):
        mw, mh = max(1, w >> m), max(1, h >> m)
        if fmt.startswith("DXT"):
            sz = _mip_size(fmt, mw, mh)
            chunks.append(d[pos:pos + sz])
            pos += sz
            # RSX pads mips of compressed textures to 128 bytes? keep sequential (offsets table confirms)
        else:
            bpp = {"B8": 1, "A8R8G8B8": 4, "R5G6B5": 2, "A1R5G5B5": 2, "A4R4G4B4": 2, "G8B8": 2}[fmt]
            sz = mw * mh * bpp
            raw = d[pos:pos + sz]
            if not t["linear"]:
                raw = _unswizzle(raw, mw, mh, bpp)
            if fmt == "A8R8G8B8":
                a = np.frombuffer(raw, np.uint8).reshape(-1, 4)       # big-endian ARGB in memory
                raw = a[:, [3, 2, 1, 0]].tobytes()                    # -> little-endian BGRA (D3D)
            elif bpp == 2:
                raw = np.frombuffer(raw, ">u2").astype("<u2").tobytes()
            chunks.append(raw)
            pos += sz
    return b"".join(chunks)


def dds(t, data):
    fmt, w, h, mips = t["fmt"], t["w"], t["h"], t["mips"]
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000
    pf_flags, fourcc, bits, masks = 0, b"\0\0\0\0", 0, (0, 0, 0, 0)
    if fmt.startswith("DXT"):
        pf_flags, fourcc = 0x4, fmt.encode()
        linsize = _mip_size(fmt, w, h)
        DDSD |= 0x80000
    else:
        linsize = w * {"B8": 1, "A8R8G8B8": 4}.get(fmt, 2)
        DDSD |= 0x8
        if fmt == "A8R8G8B8":
            pf_flags, bits, masks = 0x41, 32, (0xFF0000, 0xFF00, 0xFF, 0xFF000000)
        elif fmt == "B8":
            pf_flags, bits, masks = 0x20000, 8, (0xFF, 0, 0, 0)
        elif fmt == "R5G6B5":
            pf_flags, bits, masks = 0x40, 16, (0xF800, 0x7E0, 0x1F, 0)
        elif fmt == "A1R5G5B5":
            pf_flags, bits, masks = 0x41, 16, (0x7C00, 0x3E0, 0x1F, 0x8000)
        elif fmt == "A4R4G4B4":
            pf_flags, bits, masks = 0x41, 16, (0xF00, 0xF0, 0xF, 0xF000)
        else:
            raise ValueError(f"unsupported {fmt}")
    hdr = struct.pack("<4sIIIIIII", b"DDS ", 124, DDSD, h, w, linsize, 0, mips) + b"\0" * 44
    hdr += struct.pack("<II4sIIIII", 32, pf_flags, fourcc, bits, *masks)
    caps = 0x1000 | (0x400008 if mips > 1 else 0)
    hdr += struct.pack("<IIIII", caps, 0, 0, 0, 0)
    return hdr + data


def preview_png(t, data, path):
    """Decode mip 0 of DXT1/5 for a visual check."""
    import zlib as z
    w, h = t["w"], t["h"]
    img = np.zeros((h, w, 4), np.uint8)
    bs = 8 if t["fmt"] == "DXT1" else 16
    p = 0
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            blk = data[p:p + bs]
            p += bs
            cb = blk[-8:]
            c0, c1, bits = struct.unpack("<HHI", cb)

            def rgb(c):
                return [((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63, (c & 31) * 255 // 31]
            p0, p1 = rgb(c0), rgb(c1)
            if c0 > c1 or bs == 16:
                pal = [p0, p1, [(2 * a + b) // 3 for a, b in zip(p0, p1)], [(a + 2 * b) // 3 for a, b in zip(p0, p1)]]
            else:
                pal = [p0, p1, [(a + b) // 2 for a, b in zip(p0, p1)], [0, 0, 0]]
            for i in range(16):
                y, x = by + i // 4, bx + i % 4
                if y < h and x < w:
                    img[y, x, :3] = pal[(bits >> (2 * i)) & 3]
                    img[y, x, 3] = 255
    raw = b"".join(b"\0" + img[y].tobytes() for y in range(h))
    chunk = lambda t_, b: struct.pack(">I", len(b)) + t_ + b + struct.pack(">I", z.crc32(t_ + b) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + \
        chunk(b"IDAT", z.compress(raw)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)
