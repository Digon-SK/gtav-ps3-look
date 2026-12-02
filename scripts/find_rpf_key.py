"""Brute-force the RPF7 AES-256 key out of a binary (PS3 EBOOT.elf, GTA5.exe, ...).

Usage: python -I find_rpf_key.py <binary> <archive.rpf> [step]

Tries every `step`-aligned 32-byte window of the binary as an AES-256-ECB key
and decrypts the first TOC block of the archive. The right key yields the root
directory entry: name offset 0, marker 0x7FFFFF00, entries index 1.
RAGE sometimes runs the AES pass 16 times, so both 1x and 16x are checked.
Work is split across all CPU cores.
"""
import os
import sys
from multiprocessing import Pool

from Crypto.Cipher import AES

MARK_BE = b"\x7f\xff\xff\x00"
MARK_LE = b"\x00\xff\xff\x7f"

_data = b""
_block = b""


def looks_like_root(blk: bytes) -> bool:
    # Field order differs between platforms (uint32 vs uint64 packing), so
    # accept the directory marker at any 4-byte slot of the block.
    for i in (0, 4, 8, 12):
        if blk[i:i + 4] in (MARK_BE, MARK_LE):
            return True
    return False


def _init(path, block):
    global _data, _block
    _data = open(path, "rb").read()
    _block = block


def scan(args):
    start, end, step = args
    hits = []
    data, block = _data, _block
    for off in range(start, min(end, len(data) - 32), step):
        key = data[off:off + 32]
        if len(set(key)) < 20:  # real keys are high-entropy
            continue
        c = AES.new(key, AES.MODE_ECB)
        d = c.decrypt(block)
        if looks_like_root(d):
            hits.append((off, key.hex(), 1, d.hex()))
            continue
        for _ in range(15):
            d = c.decrypt(d)
        if looks_like_root(d):
            hits.append((off, key.hex(), 16, d.hex()))
    return hits


def main():
    path, rpf = sys.argv[1], sys.argv[2]
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with open(rpf, "rb") as f:
        f.seek(16)
        block = f.read(16)
    size = os.path.getsize(path)
    chunk = 1 << 20
    jobs = [(s, s + chunk, step) for s in range(0, size, chunk)]
    with Pool(os.cpu_count(), initializer=_init, initargs=(path, block)) as pool:
        found = False
        for hits in pool.imap_unordered(scan, jobs):
            for off, key, rounds, d in hits:
                found = True
                print(f"offset=0x{off:X} rounds={rounds} key={key} root={d}", flush=True)
    if not found:
        print("no key found")


if __name__ == "__main__":
    main()
