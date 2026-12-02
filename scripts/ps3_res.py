"""GTA V PS3 resource reader (RSC7, 32-bit big-endian) + drawable / EDGE geometry walker.

Resource layout (PS3): 16-byte header, raw-deflate body = system segment
(pointers 0x5xxxxxxx) followed by graphics segment (0x6xxxxxxx). Segment sizes
use the PC page-flag encoding with a 256-byte base page.
"""
import struct
import zlib


def seg_size(flags):
    s = ((flags >> 27) & 1) + (((flags >> 26) & 1) << 1) + (((flags >> 25) & 1) << 2) + \
        (((flags >> 24) & 1) << 3) + (((flags >> 17) & 0x7F) << 4) + (((flags >> 11) & 0x3F) << 5) + \
        (((flags >> 7) & 0xF) << 6) + (((flags >> 5) & 3) << 7) + (((flags >> 4) & 1) << 8)
    return (0x100 << (flags & 0xF)) * s


class Res:
    def __init__(self, raw, sysflags, gfxflags):
        self.d = zlib.decompress(raw[16:], -15)
        self.sys = seg_size(sysflags)
        self.gfx = len(self.d) - self.sys

    def off(self, ptr):
        if ptr >> 28 == 5:
            return ptr & 0x0FFFFFFF
        if ptr >> 28 == 6:
            return self.sys + (ptr & 0x0FFFFFFF)
        return None

    def u8(self, o):
        return self.d[o]

    def u16(self, o):
        return struct.unpack_from(">H", self.d, o)[0]

    def u32(self, o):
        return struct.unpack_from(">I", self.d, o)[0]

    def f32(self, o):
        return struct.unpack_from(">f", self.d, o)[0]

    def ptr(self, o):
        return self.off(self.u32(o))

    def plist(self, o):
        """ResourcePointerList: (ptr, u16 count, u16 cap) -> list of offsets."""
        p, n = self.ptr(o), self.u16(o + 4)
        if p is None:
            return []
        return [self.ptr(p + 4 * i) for i in range(n)]

    def cstr(self, o):
        return self.d[o:self.d.index(b"\0", o)].decode("latin1")


def stream_desc(r, o):
    if o is None:
        return None
    nattr, stride, nblocks = r.u8(o), r.u8(o + 1), r.u8(o + 2)
    blocks = []
    for i in range(nblocks):
        b = r.d[o + 8 + 8 * i:o + 16 + 8 * i]
        blocks.append(b)
    attrs, fixed = [], {}
    for i, b in enumerate(blocks[:nattr]):
        attrs.append({"offset": b[0], "format": b[1], "count": b[2], "id": b[3], "size": b[4],
                      "slot": b[5], "fixed": b[6], "block_off": o + 8 + 8 * i})
    for a in attrs:
        if a["format"] == 8 and a["fixed"]:
            fo = a["block_off"] + a["fixed"]
            raw = r.d[fo:fo + 2 * a["count"]]
            a["bits"] = [(raw[2 * k], raw[2 * k + 1]) for k in range(a["count"])]  # (int, frac)
            fixed[a["id"]] = a["bits"]
    return {"nattr": nattr, "stride": stride, "attrs": attrs, "fixed": fixed}


EDGE_GEOM_VFT = 0x0CB78A00


def standard_geometry(r, go):
    """Plain grmGeometry: grcVertexBufferGCM + grcIndexBufferGCM (used by billboard LODs)."""
    vb, ib = r.ptr(go + 0xC), r.ptr(go + 0x1C)
    stride = r.u16(vb + 4)
    nverts = r.u32(vb + 0xC)
    data = r.ptr(vb + 8)
    decl = r.ptr(vb + 0x18)
    flags = r.u32(decl)
    types = struct.unpack_from(">Q", r.d, decl + 8)[0]
    nidx = r.u32(ib + 4)
    idata = r.ptr(ib + 8)
    return {"kind": "std", "nverts": nverts, "nidx": nidx, "stride": stride, "decl_flags": flags,
            "decl_types": types, "vb_off": data, "ib_off": idata}


def edge_geometry(r, go):
    """Parse a PS3 geometry (grmGeometryEdge) -> dict with EDGE config + raw streams."""
    # plain geometries carry a vertex-buffer pointer at +0xC and an index-buffer pointer at
    # +0x1C; EDGE geometries point +0xC at their inline config and have no pointer at +0x1C
    if r.u32(go + 0x1C) >> 28 == 5 and r.ptr(go + 0x1C) is not None:
        return standard_geometry(r, go)
    cfg = r.ptr(go + 0xC)
    if cfg is None:
        return None
    c = r.d[cfg:cfg + 0x90]
    g = {"cfg_off": cfg, "flags": c[0], "in_fmt": c[2], "out_fmt": c[4], "idx_flavor": c[6] >> 4,
         "skin_flavor": c[6] & 15, "nverts": struct.unpack_from(">H", c, 8)[0],
         "nidx": struct.unpack_from(">H", c, 10)[0]}
    g["idx_off"] = r.off(struct.unpack_from(">I", c, 16)[0])
    g["idx_size"] = struct.unpack_from(">H", c, 20)[0]
    g["spu_off"] = r.off(struct.unpack_from(">I", c, 24)[0])
    g["spu_size"] = struct.unpack_from(">H", c, 32)[0]
    g["rsx_off"] = r.off(struct.unpack_from(">I", c, 44)[0])
    g["rsx_size"] = struct.unpack_from(">I", c, 48)[0]
    g["pos_offsets_off"] = r.off(struct.unpack_from(">I", c, 0x60)[0])
    g["spu_desc"] = stream_desc(r, r.off(struct.unpack_from(">I", c, 0x68)[0]))
    g["rsx_desc"] = stream_desc(r, r.off(struct.unpack_from(">I", c, 0x74)[0]))
    # secondary SPU input stream (e.g. vertex colours of tree leaves)
    g["spu2_off"] = r.off(struct.unpack_from(">I", c, 28)[0])
    g["spu2_size"] = struct.unpack_from(">H", c, 38)[0]
    g["spu2_desc"] = stream_desc(r, r.off(struct.unpack_from(">I", c, 0x6C)[0]))
    g["kind"] = "edge"
    return g


def drawable(r, base=0):
    """Walk an rmcDrawable at `base` -> dict with lods -> models -> geometries."""
    out = {"lod_dist": [r.f32(base + 0x50 + 4 * i) for i in range(4)], "lods": []}
    for li in range(4):
        lo = r.ptr(base + 0x40 + 4 * li)
        models = []
        if lo is not None:
            for mo in r.plist(lo):
                geoms = []
                for go in r.plist(mo + 4):
                    geoms.append(edge_geometry(r, go))
                smap_o = r.ptr(mo + 0x10)
                smap = [r.u16(smap_o + 2 * i) for i in range(len(geoms))] if smap_o is not None else []
                models.append({"geoms": geoms, "shader_map": smap})
        out["lods"].append(models)
    return out
