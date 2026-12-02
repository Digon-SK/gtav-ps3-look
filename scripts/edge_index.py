"""EDGE compressed index decoder (GTA V PS3), reverse-engineered from PS3/PC known pairs.

Block layout (big-endian, bit streams MSB-first):
  u16 h0      number of explicit index values (section B)
  u16 h1      bias subtracted from every explicit value
  u16 h2      size in bytes of section A
  u8  w       bit width of explicit values
  u8  0
  A  [h2 bytes]            1 flag per index read: 0 = next new vertex, 1 = explicit value
  C  [ceil(2*tris/8)]      2 bits per triangle:
                             3       -> triangle of 3 reads
                             0, 1, 2 -> shares edge (2,1,0)[code] of the previous triangle
                                        (a, b) = that edge, new triangle = (b, a, read())
  B  [h0 * w bits]         explicit values, delta coded with stride 8:
                             v[i] = (x[i] - h1) + v[i - 8]      (v[<0] = 0)
"""
import math
import struct


def _bits(data):
    return int.from_bytes(data, "big"), len(data) * 8


def decode(comp, ntris):
    h0, h1, h2 = struct.unpack_from(">3H", comp, 0)
    w = comp[6]
    cb = math.ceil(2 * ntris / 8)
    av, an = _bits(comp[8:8 + h2])
    cv, cn = _bits(comp[8 + h2:8 + h2 + cb])
    bv, bn = _bits(comp[8 + h2 + cb:8 + h2 + cb + math.ceil(h0 * w / 8)])
    vals = []
    for i in range(h0):
        x = (bv >> (bn - (i + 1) * w)) & ((1 << w) - 1) if w else 0
        vals.append(x - h1 + (vals[i - 8] if i >= 8 else 0))
    st = [0, 0, 0]          # flag pos, value pos, next new vertex

    def read():
        f = (av >> (an - 1 - st[0])) & 1
        st[0] += 1
        if f == 0:
            v = st[2]
            st[2] += 1
            return v
        v = vals[st[1]]
        st[1] += 1
        return v

    out = []
    prev = None
    for k in range(ntris):
        code = (cv >> (cn - 2 * (k + 1))) & 3
        if code == 3 or prev is None:
            t = (read(), read(), read())
        else:
            p0, p1, p2 = prev
            a, b = ((p2, p0), (p1, p2), (p0, p1))[code]
            t = (b, a, read())
        out.append(t)
        prev = t
    return out


def decode_indices(comp, nidx):
    tris = decode(comp, nidx // 3)
    return [i for t in tris for i in t]
