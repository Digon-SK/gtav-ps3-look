"""Reader / extractor for GTA V PS3 RPF7 archives (big-endian, AES TOC).

Usage:
  python -I rpf7_ps3.py <key.txt> list    <archive.rpf> [glob]
  python -I rpf7_ps3.py <key.txt> extract <archive.rpf> <out_dir> [glob]

Nested .rpf archives are walked recursively; their paths appear as
`outer.rpf/inner.rpf/dir/file`. The glob (fnmatch, case-insensitive) is
matched against that full path, e.g. "*.fxc" or "*shaders*".

PS3 layout (per 16-byte TOC entry, big-endian):
  directory: u32 0x7FFFFF00 | u32 name_off | u32 first_child | u32 child_count
  file:      u64 (offset_blocks:24 | stored_size:24 | name_off:16)
             u32 uncompressed_size (binary) / flags (resource) | u32 extra
             offset_blocks has bit 0x800000 set for resource files.
"""
import fnmatch
import os
import struct
import sys
import zlib

from Crypto.Cipher import AES

DIR_MARK = 0x7FFFFF00
RES_BIT = 0x800000


class Entry:
    __slots__ = ("path", "is_dir", "offset", "stored", "size", "flag", "resource", "raw")


class Rpf:
    def __init__(self, f, base, key, label):
        self.f, self.base, self.key, self.label = f, base, key, label
        f.seek(base)
        magic, n, nlen, enc = struct.unpack(">4sIII", f.read(16))
        if magic != b"RPF7":
            raise ValueError(f"{label}: not RPF7 ({magic!r})")
        toc = f.read(n * 16 + nlen)
        if enc not in (0, 0x4E45504F):  # anything but OPEN is AES on PS3
            toc = AES.new(key, AES.MODE_ECB).decrypt(toc[: len(toc) // 16 * 16]) + toc[len(toc) // 16 * 16:]
        self.raw = [toc[i * 16:(i + 1) * 16] for i in range(n)]
        self.names = toc[n * 16:]
        self.entries = []
        self._walk(0, "")

    def _name(self, off):
        end = self.names.index(b"\0", off)
        return self.names[off:end].decode("latin1")

    def _walk(self, idx, prefix):
        e = self.raw[idx]
        first = struct.unpack(">I", e[:4])[0]
        if first == DIR_MARK:
            _, name_off, child, count = struct.unpack(">IIII", e)
            name = self._name(name_off) if idx else ""
            path = f"{prefix}{name}/" if name else prefix
            for c in range(child, child + count):
                self._walk(c, path)
            return
        hi, a, b = struct.unpack(">QII", e)
        ent = Entry()
        ent.offset = (hi >> 40) & 0xFFFFFF
        ent.stored = (hi >> 16) & 0xFFFFFF
        ent.path = prefix + self._name(hi & 0xFFFF)
        ent.resource = bool(ent.offset & RES_BIT)
        ent.offset &= 0x7FFFFF
        ent.size, ent.flag, ent.raw = a, b, e
        ent.is_dir = False
        self.entries.append(ent)

    def read(self, ent):
        """Return the file bytes (decrypted + inflated for binary files)."""
        pos = self.base + ent.offset * 512
        self.f.seek(pos)
        if ent.resource:
            n = ent.stored
            if n == 0xFFFFFF:  # size stored in the resource header
                hdr = self.f.read(16)
                n = struct.unpack(">I", hdr[2:6])[0]  # best effort
                self.f.seek(pos)
            return self.f.read(n)
        n = ent.stored or ent.size
        data = self.f.read(n)
        if ent.flag:
            k = len(data) // 16 * 16
            data = AES.new(self.key, AES.MODE_ECB).decrypt(data[:k]) + data[k:]
        if ent.stored:
            data = zlib.decompress(data, -15)
        return data

    def child(self, ent):
        """Open a nested RPF entry (stored uncompressed inside the parent)."""
        return Rpf(self.f, self.base + ent.offset * 512, self.key, f"{self.label}/{ent.path}")


def walk(rpf, prefix=""):
    for ent in rpf.entries:
        full = prefix + ent.path
        if ent.path.lower().endswith(".rpf") and not ent.resource:
            yield rpf, ent, full
            try:
                yield from walk(rpf.child(ent), full + "/")
            except ValueError as ex:
                print(f"  ! {ex}", file=sys.stderr)
        else:
            yield rpf, ent, full


def main():
    key = bytes.fromhex(open(sys.argv[1]).read().strip())
    cmd, path = sys.argv[2], sys.argv[3]
    out = sys.argv[4] if cmd == "extract" else None
    pat = (sys.argv[5] if cmd == "extract" else sys.argv[4] if len(sys.argv) > 4 else "*").lower()
    with open(path, "rb") as f:
        root = Rpf(f, 0, key, os.path.basename(path))
        count = 0
        for rpf, ent, full in walk(root):
            if not fnmatch.fnmatch(full.lower(), pat):
                continue
            count += 1
            if cmd == "list":
                kind = "RES" if ent.resource else "BIN"
                print(f"{kind} {ent.size:>10} {ent.stored:>9} {full}")
            else:
                data = rpf.read(ent)
                dst = os.path.join(out, *full.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as o:
                    o.write(data)
        print(f"{count} entries", file=sys.stderr)


if __name__ == "__main__":
    main()
