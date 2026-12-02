"""GTA V PC (legacy) RPF7 reader: AES / NG / OPEN archives, nested archives.

Python port of the relevant parts of CodeWalker (GTAKeys.cs, GTACrypto.cs,
RpfFile.cs - MIT licensed). Keys are derived from the user's own GTA5.exe plus
CodeWalker's magic.dat, then cached in <cache> so later runs are instant.

Usage:
  python -I pc_rpf.py <GTA5.exe> <magic.dat> <cache.npz> list    <archive.rpf> [glob]
  python -I pc_rpf.py <GTA5.exe> <magic.dat> <cache.npz> extract <archive.rpf> <out_dir> [glob]
"""
import fnmatch
import hashlib
import os
import struct
import sys
import zlib

import numpy as np
from Crypto.Cipher import AES

PC_AES_KEY_SHA1 = bytes([0xA0, 0x79, 0x61, 0x28, 0xA7, 0x75, 0x72, 0x0A, 0xC2, 0x04,
                         0xD9, 0x81, 0x9F, 0x68, 0xC1, 0x72, 0xE3, 0x95, 0x2C, 0x6D])
ENC_NONE, ENC_OPEN, ENC_AES, ENC_NG = 0, 0x4E45504F, 0x0FFFFFF9, 0x0FEFFFFF


# ---------------------------------------------------------------- key setup --
class DotNetRandom:
    """System.Random(int seed) - the legacy subtractive generator."""
    MBIG, MSEED = 2147483647, 161803398

    def __init__(self, seed):
        sub = 2147483647 if seed == -2147483648 else abs(seed)
        sa = [0] * 56
        mj = self.MSEED - sub
        sa[55] = mj
        mk = 1
        for i in range(1, 55):
            ii = (21 * i) % 55
            sa[ii] = mk
            mk = mj - mk
            if mk < 0:
                mk += self.MBIG
            mj = sa[ii]
        for _ in range(1, 5):
            for i in range(1, 56):
                sa[i] -= sa[1 + (i + 30) % 55]
                # emulate int32 wraparound then fix negatives
                sa[i] = ((sa[i] + 2**31) % 2**32) - 2**31
                if sa[i] < 0:
                    sa[i] += self.MBIG
        self.sa, self.inext, self.inextp = sa, 0, 21

    def sample(self):
        a = self.inext + 1
        if a >= 56:
            a = 1
        b = self.inextp + 1
        if b >= 56:
            b = 1
        r = self.sa[a] - self.sa[b]
        if r == self.MBIG:
            r -= 1
        if r < 0:
            r += self.MBIG
        self.sa[a] = r
        self.inext, self.inextp = a, b
        return r

    def next_bytes(self, n):
        return bytes(self.sample() & 0xFF for _ in range(n))


def jenk(data: bytes) -> int:
    h = 0
    for c in data:
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    h = (h + (h << 15)) & 0xFFFFFFFF
    return h


def find_aes_key(exe: bytes) -> bytes:
    for off in range(0, len(exe) - 32, 8):
        k = exe[off:off + 32]
        if hashlib.sha1(k).digest() == PC_AES_KEY_SHA1:
            return k
    raise SystemExit("PC AES key not found in GTA5.exe")


def derive_keys(exe_path, magic_path):
    aes = find_aes_key(open(exe_path, "rb").read())
    m = np.frombuffer(open(magic_path, "rb").read(), dtype=np.uint8)
    seed = jenk(aes)
    seed = seed - 2**32 if seed >= 2**31 else seed           # (int) cast
    rnd = DotNetRandom(seed)
    acc = m.astype(np.int32)
    for _ in range(4):
        acc -= np.frombuffer(rnd.next_bytes(len(m)), dtype=np.uint8)
    db = (acc & 0xFF).astype(np.uint8).tobytes()
    k = len(db) // 16 * 16
    db = AES.new(aes, AES.MODE_ECB).decrypt(db[:k]) + db[k:]
    b = zlib.decompress(db, -15)
    ng_keys = np.frombuffer(b[:27472], dtype="<u4").reshape(101, 68)
    tables = np.frombuffer(b[27472:27472 + 278528], dtype="<u4").reshape(17, 16, 256)
    lut = np.frombuffer(b[306000:306256], dtype=np.uint8)
    return aes, ng_keys, tables, lut


class Keys:
    def __init__(self, exe, magic, cache):
        if cache and os.path.exists(cache):
            z = np.load(cache)
            self.aes, self.ng, self.tab, self.lut = bytes(z["aes"]), z["ng"], z["tab"], z["lut"]
        else:
            self.aes, self.ng, self.tab, self.lut = derive_keys(exe, magic)
            if cache:
                np.savez(cache, aes=np.frombuffer(self.aes, np.uint8), ng=self.ng, tab=self.tab, lut=self.lut)

    def gta5_hash(self, text):
        r = 0
        for ch in text:
            t = (1025 * (int(self.lut[ord(ch)]) + r)) & 0xFFFFFFFF
            r = (t >> 6) ^ t
        r9 = (9 * r) & 0xFFFFFFFF
        return (32769 * ((r9 >> 11) ^ r9)) & 0xFFFFFFFF

    def ng_key(self, name, length):
        # C# uint arithmetic: the sum wraps at 2^32 before the modulo
        return self.ng[((self.gta5_hash(name) + length + 61) & 0xFFFFFFFF) % 101]

    def decrypt_ng(self, data: bytes, name: str, length: int) -> bytes:
        key = self.ng_key(name, length).reshape(17, 4)
        n = len(data) // 16
        if n == 0:
            return data
        blk = np.frombuffer(data[:n * 16], dtype=np.uint8).reshape(n, 16).copy()
        tab = self.tab
        rows_a = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]
        rows_b = [(0, 7, 10, 13), (1, 4, 11, 14), (2, 5, 8, 15), (3, 6, 9, 12)]
        for rnd in range(17):
            rows = rows_b if 2 <= rnd <= 15 else rows_a
            t = tab[rnd]
            out = np.empty((n, 4), dtype=np.uint32)
            for w, idx in enumerate(rows):
                x = np.full(n, key[rnd][w], dtype=np.uint32)
                for i in idx:
                    x ^= t[i][blk[:, i]]
                out[:, w] = x
            blk = out.astype("<u4").view(np.uint8).reshape(n, 16)
        return blk.tobytes() + data[n * 16:]


# ------------------------------------------------------------------ archive --
class Entry:
    __slots__ = ("path", "name", "offset", "stored", "size", "encrypted", "resource", "sysf", "gfxf",
                 "index")


class Rpf:
    def __init__(self, f, base, size, name, keys):
        self.f, self.base, self.size, self.name, self.keys = f, base, size, name, keys
        f.seek(base)
        magic, n, nlen, enc = struct.unpack("<4sIII", f.read(16))
        if magic != b"7FPR":
            raise ValueError(f"{name}: not RPF7")
        ents, names = f.read(n * 16), f.read(nlen)
        if enc == ENC_AES:
            c = AES.new(keys.aes, AES.MODE_ECB)
            ents = c.decrypt(ents)
            names = c.decrypt(names[:len(names) // 16 * 16]) + names[len(names) // 16 * 16:]
        elif enc not in (ENC_NONE, ENC_OPEN):
            ents = keys.decrypt_ng(ents, name, size)
            names = keys.decrypt_ng(names, name, size)
        self.enc = enc
        self.raw = [ents[i * 16:(i + 1) * 16] for i in range(n)]
        self.names = names
        self.entries = []
        self._walk(0, "")

    def _name(self, off):
        return self.names[off:self.names.index(b"\0", off)].decode("latin1")

    def _walk(self, idx, prefix):
        e = self.raw[idx]
        y, x = struct.unpack_from("<II", e)
        if x == 0x7FFFFF00:
            name_off, _, child, count = struct.unpack("<IIII", e)
            nm = self._name(name_off) if idx else ""
            path = f"{prefix}{nm}/" if nm else prefix
            for c in range(child, child + count):
                self._walk(c, path)
            return
        ent = Entry()
        ent.index = idx
        buf = struct.unpack_from("<Q", e)[0]
        ent.name = self._name(buf & 0xFFFF)
        ent.path = prefix + ent.name
        ent.stored = (buf >> 16) & 0xFFFFFF
        ent.offset = (buf >> 40) & 0xFFFFFF
        ent.resource = bool(x & 0x80000000)
        if ent.resource:
            ent.offset &= 0x7FFFFF
            ent.sysf, ent.gfxf = struct.unpack_from("<II", e, 8)
            ent.size, ent.encrypted = ent.stored, ent.name.lower().endswith(".ysc")
        else:
            ent.size, encflag = struct.unpack_from("<II", e, 8)
            ent.encrypted = encflag == 1
            ent.sysf = ent.gfxf = 0
        self.entries.append(ent)

    def read(self, ent):
        self.f.seek(self.base + ent.offset * 512)
        if ent.resource:
            data = self.f.read(ent.stored)
            # the first 16 stored bytes are not a usable header: rebuild RSC7 from the entry flags
            ver = (((ent.sysf >> 28) & 0xF) << 4) | ((ent.gfxf >> 28) & 0xF)
            return struct.pack("<4I", 0x37435352, ver, ent.sysf, ent.gfxf) + data[16:]
        n = ent.stored or ent.size
        data = self.f.read(n)
        if ent.encrypted:
            if self.enc == ENC_AES:
                k = len(data) // 16 * 16
                data = AES.new(self.keys.aes, AES.MODE_ECB).decrypt(data[:k]) + data[k:]
            else:
                data = self.keys.decrypt_ng(data, ent.name, ent.size)
        if ent.stored:
            data = zlib.decompress(data, -15)
        return data

    def child(self, ent):
        return Rpf(self.f, self.base + ent.offset * 512, ent.size, ent.name, self.keys)


def walk(rpf, prefix=""):
    for ent in rpf.entries:
        full = prefix + ent.path
        yield rpf, ent, full
        if not ent.resource and ent.name.lower().endswith(".rpf"):
            try:
                yield from walk(rpf.child(ent), full + "/")
            except ValueError as ex:
                print(f"  ! {ex}", file=sys.stderr)


def open_archive(path, keys):
    f = open(path, "rb")
    return Rpf(f, 0, os.path.getsize(path), os.path.basename(path).lower(), keys)


def main():
    exe, magic, cache, cmd, path = sys.argv[1:6]
    keys = Keys(exe, magic, cache)
    out = sys.argv[6] if cmd == "extract" else None
    rest = sys.argv[7:] if cmd == "extract" else sys.argv[6:]
    pat = (rest[0] if rest else "*").lower()
    root = open_archive(path, keys)
    count = 0
    for rpf, ent, full in walk(root):
        if not fnmatch.fnmatch(full.lower(), pat):
            continue
        count += 1
        if cmd == "list":
            print(f"{'RES' if ent.resource else 'BIN'} {ent.size:>10} {full}")
        else:
            data = rpf.read(ent)
            dst = os.path.join(out, *full.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(data)
    print(f"{count} entries", file=sys.stderr)


if __name__ == "__main__":
    main()
