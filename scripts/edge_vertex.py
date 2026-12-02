"""Decode EDGE vertex streams (SPU fixed-point positions + RSX-only attributes)."""
import struct

import numpy as np

# EDGE attribute formats (as seen in GTA V PS3 data)
F_I16N, F_F32, F_F16, F_U8N, F_I16, F_X11Y11Z10N, F_U8, F_FIXED = 1, 2, 3, 4, 5, 6, 7, 8
# EDGE attribute ids
A_POS, A_NORMAL, A_TANGENT, A_BINORMAL, A_UV0, A_UV1, A_UV2, A_UV3, A_COLOR = 1, 2, 3, 4, 5, 6, 7, 8, 9


def _half(h):
    return float(np.frombuffer(struct.pack("<H", h), dtype=np.float16)[0])


def _bits(data, bitpos, n):
    """MSB-first bit field from bytes."""
    byte = bitpos >> 3
    chunk = int.from_bytes(data[byte:byte + 8].ljust(8, b"\0"), "big")
    return (chunk >> (64 - (bitpos & 7) - n)) & ((1 << n) - 1)


def decode_attr(a, data, base):
    f, n = a["format"], a["count"]
    o = base + a["offset"]
    if f == F_F32:
        return list(struct.unpack_from(f">{n}f", data, o))
    if f == F_F16:
        return [_half(x) for x in struct.unpack_from(f">{n}H", data, o)]
    if f == F_I16N:
        return [max(-1.0, x / 32767.0) for x in struct.unpack_from(f">{n}h", data, o)]
    if f == F_I16:
        return [float(x) for x in struct.unpack_from(f">{n}h", data, o)]
    if f == F_U8N:
        return [x / 255.0 for x in data[o:o + n]]
    if f == F_U8:
        return [float(x) for x in data[o:o + n]]
    if f == F_X11Y11Z10N:
        v = struct.unpack_from(">I", data, o)[0]
        x = v & 0x7FF
        y = (v >> 11) & 0x7FF
        z = (v >> 22) & 0x3FF
        sx = x - 0x800 if x & 0x400 else x
        sy = y - 0x800 if y & 0x400 else y
        sz = z - 0x400 if z & 0x200 else z
        return [sx / 1023.0, sy / 1023.0, sz / 511.0]
    raise ValueError(f"format {f}")


def decode_positions(g, r):
    """Fixed-point bit-packed positions from the SPU input stream."""
    desc = g["spu_desc"]
    a = [x for x in desc["attrs"] if x["id"] == A_POS][0]
    bits = a["bits"]
    offs = struct.unpack_from(f">{a['count']}i", r.d, g["pos_offsets_off"])
    out = []
    stride_bits = desc["stride"] * 8
    for v in range(g["nverts"]):
        bp = v * stride_bits + a["offset"] * 8
        comp = []
        for k, (ib, fb) in enumerate(bits):
            n = ib + fb
            raw = _bits(g["spu_bytes"], bp, n)
            bp += n
            comp.append((raw + offs[k]) / float(1 << fb))
        out.append(comp)
    return out


def decode_rsx(g):
    desc = g["rsx_desc"]
    out = {}
    for a in desc["attrs"]:
        out[a["id"]] = [decode_attr(a, g["rsx_bytes"], v * desc["stride"]) for v in range(g["nverts"])]
    return out
