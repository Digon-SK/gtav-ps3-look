"""Read files from an Xbox 360 Games-on-Demand (SVOD) container holding an XDVDFS image."""
import os
import struct

BPP, BPS, BS = 0xA1C4, 0xCC, 0x1000


class God:
    def __init__(self, data_dir):
        self.parts = sorted(os.path.join(data_dir, n) for n in os.listdir(data_dir) if n.startswith("Data"))
        self.fh = {}
        for blk in range(0, 64):
            if self.block(blk)[:20] == b"MICROSOFT*XBOX*MEDIA":
                self.base = blk * BS - 0x10000
                break
        vd = self.read(0x10000, 0x800)
        self.root_sector, self.root_size = struct.unpack_from("<II", vd, 20)

    def block(self, i):
        part, w = divmod(i, BPP)
        s, j = divmod(w, BPS)
        f = self.fh.get(part) or open(self.parts[part], "rb")
        self.fh[part] = f
        f.seek((1 + s * (BPS + 1) + 1 + j) * BS)
        return f.read(BS)

    def read(self, off, size):
        off += self.base
        out = bytearray()
        while size > 0:
            b, o = divmod(off, BS)
            chunk = self.block(b)[o:o + size]
            out += chunk
            off += len(chunk)
            size -= len(chunk)
        return bytes(out)

    def listdir(self, sector, size):
        data = self.read(sector * 0x800, size)
        out = {}

        def walk(o):
            if o * 4 + 14 > len(data):
                return
            l, r, sec, sz, attr, nl = struct.unpack_from("<HHIIBB", data, o * 4)
            if l == 0xFFFF:
                return
            name = data[o * 4 + 14:o * 4 + 14 + nl].decode("latin1")
            out[name] = (sec, sz, bool(attr & 0x10))
            if l:
                walk(l)
            if r:
                walk(r)
        walk(0)
        return out

    def walk(self, sector=None, size=None, prefix=""):
        sector = self.root_sector if sector is None else sector
        size = self.root_size if size is None else size
        for n, (sec, sz, d) in sorted(self.listdir(sector, size).items()):
            p = prefix + n
            if d:
                yield from self.walk(sec, sz, p + "/")
            else:
                yield p, sec, sz
