"""Brute-force search for the EDGE index decompressor among SPU functions.

For each (image, entry, argument layout): load the SPU image into LS, put a
known compressed index block in LS, call the function, and compare the u16
output against the known triangle set (rotation-invariant).

Usage: python -I edge_hunt.py <truth.pkl> <images.pkl> <eboot.elf> [image_base_hex ...]
"""
import itertools
import os
import pickle
import struct
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spu  # noqa: E402

SRC, DST, CTX = 0x38000, 0x3A000, 0x3D000
_eboot = None
_case = None


def tri_key(t):
    a, b, c = t
    r = min((a, b, c), (b, c, a), (c, a, b))
    return r


def good(out, case):
    want = sorted(tri_key(t) for t in case["tris"])
    n = case["nidx"]
    for be in (True, False):
        fmt = (">" if be else "<") + f"{n}H"
        vals = struct.unpack_from(fmt, out, 0)
        if max(vals) >= case["nverts"]:
            continue
        got = sorted(tri_key(vals[i:i + 3]) for i in range(0, n, 3))
        if got == want:
            return "EXACT" + ("-BE" if be else "-LE")
        rev = sorted(tri_key((vals[i + 2], vals[i + 1], vals[i])) for i in range(0, n, 3))
        if rev == want:
            return "EXACT-REVERSED" + ("-BE" if be else "-LE")
    return None


class Traced(spu.Spu):
    touched_src = False

    def lq(self, addr):
        if SRC <= (addr & 0x3FFF0) < SRC + 0x1000:
            self.touched_src = True
        return super().lq(addr)


def init(eboot_path, case):
    global _eboot, _case
    _eboot = open(eboot_path, "rb").read()
    _case = case


def try_entry(job):
    base, entry = job
    c = _case
    vals = {"src": SRC, "dst": DST, "nidx": c["nidx"], "nverts": c["nverts"], "tris": c["nidx"] // 3,
            "size": len(c["comp"]), "ctx": CTX}
    layouts = list(itertools.permutations(["src", "dst", "nidx", "nverts"], 3)) + \
        [("ctx",), ("src", "dst"), ("dst", "src")]
    img = _eboot[base:base + 0x38000].ljust(0x38000, b"\0")
    hits = []
    for lay in layouts:
        s = Traced(img + bytes(0x8000))
        s.ls[SRC:SRC + len(c["comp"])] = c["comp"]
        # a context block too, in case the function takes a struct: config-like fields + pointers
        ctxb = struct.pack(">IIIIHHI", SRC, DST, c["nidx"], c["nverts"], c["nverts"], c["nidx"], SRC)
        s.ls[CTX:CTX + len(ctxb)] = ctxb
        args = [vals[k] for k in lay]
        try:
            # quick probe: must read the source within a few thousand steps
            for i, v in enumerate(args):
                s.set_pref(3 + i, v)
            s.set_pref(0, s.RET_SENTINEL)
            s.set_w(1, [0x3FF00, 0x1000, 0, 0])
            s.pc = entry
            steps = 0
            while s.pc != s.RET_SENTINEL and steps < 60000:
                s.step()
                steps += 1
                if steps == 4000 and not s.touched_src:
                    break
            if not s.touched_src:
                continue
        except Exception:  # noqa: BLE001
            pass
        r = good(bytes(s.ls[DST:DST + 2 * c["nidx"]]), c)
        if r:
            hits.append((hex(base), hex(entry), lay, r))
    return hits


def main():
    truth = pickle.load(open(sys.argv[1], "rb"))
    case = [t for t in truth if t["bijective"] and t["name"] == "prop_coral_02" and t["key"] == (1, 0, 1)][0]
    images = pickle.load(open(sys.argv[2], "rb"))
    bases = [int(x, 16) for x in sys.argv[4:]] or sorted(images, key=lambda b: -len(images[b]))
    jobs = []
    for b in bases:
        for addr, _code in images[b]:
            jobs.append((b, addr))
    print(f"{len(jobs)} candidate entries", flush=True)
    with Pool(os.cpu_count(), initializer=init, initargs=(sys.argv[3], case)) as pool:
        done = 0
        for hits in pool.imap_unordered(try_entry, jobs, chunksize=4):
            done += 1
            for h in hits:
                print("HIT", h, flush=True)
            if done % 100 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
