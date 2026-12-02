"""Find the RPF7 AES-256 key in a PS3 guest memory dump.

Usage: python -I find_key_in_dump.py <ram.bin> <archive.rpf>

Pass 1: vectorised search for an expanded AES-256 encryption key schedule
        (w8 == w0 ^ SubWord(RotWord(w7)) ^ Rcon1 and w9 == w1 ^ w8).
Pass 2: brute force every 4-aligned 32-byte window that is high-entropy
        (fewer than 4 zero bytes and at least 20 distinct values), checked by
        decrypting the archive's first TOC block (1x and 16x AES-ECB).
Every candidate is validated against the archive before being printed.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from Crypto.Cipher import AES

SBOX = np.array([
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
], dtype=np.uint8)

MARKS = (b"\x7f\xff\xff\x00", b"\x00\xff\xff\x7f")
CHUNK = 64 << 20

_path = ""
_block = b""


def looks_like_root(blk):
    return any(blk[i:i + 4] in MARKS for i in (0, 4, 8, 12))


def check_key(key, block):
    c = AES.new(key, AES.MODE_ECB)
    d = c.decrypt(block)
    if looks_like_root(d):
        return 1, d
    for _ in range(15):
        d = c.decrypt(d)
    if looks_like_root(d):
        return 16, d
    return None


def schedule_candidates(mm):
    """Offsets where an AES-256 encryption key schedule starts (4-aligned)."""
    n = len(mm)
    for start in range(0, n - 64, CHUNK):
        seg = np.asarray(mm[start:min(n, start + CHUNK + 64)])
        m = (len(seg) - 40) // 4
        if m <= 0:
            continue
        w = lambda k, b: seg[4 * k + b: 4 * k + b + 4 * m: 4]  # byte b of word k
        t0 = SBOX[w(7, 1)] ^ 0x01
        ok = w(8, 0) == (w(0, 0) ^ t0)
        ok &= w(8, 1) == (w(0, 1) ^ SBOX[w(7, 2)])
        ok &= w(8, 2) == (w(0, 2) ^ SBOX[w(7, 3)])
        ok &= w(8, 3) == (w(0, 3) ^ SBOX[w(7, 0)])
        for b in range(4):
            ok &= w(9, b) == (w(1, b) ^ w(8, b))
        for i in np.nonzero(ok)[0]:
            off = start + 4 * int(i)
            if seg[4 * i: 4 * i + 32].any():
                yield off


def entropy_candidates(mm):
    """4-aligned offsets of 32-byte windows with < 4 zero bytes."""
    n = len(mm)
    for start in range(0, n - 32, CHUNK):
        seg = np.asarray(mm[start:min(n, start + CHUNK + 32)])
        cz = np.concatenate(([0], np.cumsum(seg == 0, dtype=np.int32)))
        m = (len(seg) - 32) // 4
        idx = np.arange(m) * 4
        zeros = cz[idx + 32] - cz[idx]
        good = idx[zeros < 4]
        yield start, good


def _init(path, block):
    global _path, _block, _mm
    _path, _block = path, block
    _mm = np.memmap(path, dtype=np.uint8, mode="r")


def brute(args):
    start, offs = args
    hits = []
    for o in offs:
        off = start + int(o)
        key = bytes(_mm[off:off + 32])
        if len(set(key)) < 20:
            continue
        r = check_key(key, _block)
        if r:
            hits.append((off, key.hex(), r[0], r[1].hex()))
    return hits


def main():
    path, rpf = sys.argv[1], sys.argv[2]
    with open(rpf, "rb") as f:
        f.seek(16)
        block = f.read(16)
    mm = np.memmap(path, dtype=np.uint8, mode="r")

    print("pass 1: key schedule scan", flush=True)
    for off in schedule_candidates(mm):
        key = bytes(mm[off:off + 32])
        r = check_key(key, block)
        tag = f"VALID rounds={r[0]} root={r[1].hex()}" if r else "schedule only (did not open archive)"
        print(f"  schedule @0x{off:08X} key={key.hex()} {tag}", flush=True)
        if r:
            return

    print("pass 2: brute force", flush=True)
    jobs = []
    for start, good in entropy_candidates(mm):
        for part in np.array_split(good, 48):
            if len(part):
                jobs.append((start, part))
    total = sum(len(p) for _, p in jobs)
    print(f"  {total:,} candidate windows", flush=True)
    with Pool(os.cpu_count(), initializer=_init, initargs=(path, block)) as pool:
        for hits in pool.imap_unordered(brute, jobs):
            for off, key, rounds, d in hits:
                print(f"  VALID @0x{off:08X} rounds={rounds} key={key} root={d}", flush=True)
                pool.terminate()
                return
    print("no key found")


if __name__ == "__main__":
    main()
