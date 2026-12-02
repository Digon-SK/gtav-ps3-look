"""Dump the emulated PS3 user memory from a running RPCS3 process.

Usage: python -I dump_ps3_ram.py <pid> <EBOOT.elf> <out.bin>

Locates RPCS3's guest memory base by finding the ELF's first loadable
segment in the host process, then writes the committed pages of the
0x00000000-0x40000000 guest range (main RAM + user heaps) to <out.bin>
as a flat image (uncommitted pages are zero-filled), so guest address ==
file offset.
"""
import ctypes
import ctypes.wintypes as wt
import struct
import sys

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
MEM_COMMIT = 0x1000
PAGE_NOACCESS = 0x01
PAGE_GUARD = 0x100

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class MBI(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_uint64),
        ("AllocationBase", ctypes.c_uint64),
        ("AllocationProtect", wt.DWORD),
        ("PartitionId", wt.WORD),
        ("RegionSize", ctypes.c_uint64),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


k32.OpenProcess.restype = wt.HANDLE
k32.VirtualQueryEx.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(MBI), ctypes.c_size_t]
k32.VirtualQueryEx.restype = ctypes.c_size_t
k32.ReadProcessMemory.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.POINTER(ctypes.c_size_t)]


def regions(h, start=0, end=1 << 47):
    addr = start
    mbi = MBI()
    while addr < end and k32.VirtualQueryEx(h, addr, ctypes.byref(mbi), ctypes.sizeof(mbi)):
        yield mbi.BaseAddress, mbi.RegionSize, mbi.State, mbi.Protect
        addr = mbi.BaseAddress + mbi.RegionSize


def read(h, addr, size):
    buf = ctypes.create_string_buffer(size)
    got = ctypes.c_size_t()
    if not k32.ReadProcessMemory(h, addr, buf, size, ctypes.byref(got)):
        return None
    return buf.raw[:got.value]


def first_load_segment(elf):
    # ELF64 big-endian (PPU)
    phoff = struct.unpack(">Q", elf[0x20:0x28])[0]
    phentsize, phnum = struct.unpack(">HH", elf[0x36:0x3A])
    for i in range(phnum):
        p = elf[phoff + i * phentsize: phoff + (i + 1) * phentsize]
        ptype, _flags, off, vaddr, _pa, filesz = struct.unpack(">IIQQQQ", p[:40])
        if ptype == 1 and filesz > 0x1000:
            return vaddr, elf[off + 0x200: off + 0x240]  # skip header-ish bytes
    raise SystemExit("no PT_LOAD")


def main():
    pid = int(sys.argv[1])
    elf = open(sys.argv[2], "rb").read()
    out = sys.argv[3]
    vaddr, needle = first_load_segment(elf)
    h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        raise SystemExit(f"OpenProcess failed: {ctypes.get_last_error()}")

    # Optional 4th arg: explicit host base. RPCS3's main view keeps guest
    # pages PAGE_NOACCESS for write tracking; its "sudo" mirror (usually the
    # main base + 4 GiB) has the same bytes readable.
    base = int(sys.argv[4], 16) if len(sys.argv) > 4 else None
    for addr, size, state, prot in ([] if base is not None else regions(h)):
        if state != MEM_COMMIT or prot & (PAGE_NOACCESS | PAGE_GUARD) or size > (64 << 20):
            continue
        data = read(h, addr, size)
        if not data:
            continue
        i = data.find(needle)
        if i >= 0:
            cand = addr + i - (vaddr + 0x200)
            if cand % 0x10000 == 0:
                base = cand
                break
    if base is None:
        raise SystemExit("guest memory base not found (game not loaded yet?)")
    print(f"guest base = 0x{base:X}")

    span = 0x40000000
    total = 0
    with open(out, "wb") as f:
        f.truncate(span)
        for addr, size, state, prot in regions(h, base, base + span):
            if state != MEM_COMMIT or prot & (PAGE_NOACCESS | PAGE_GUARD):
                continue
            lo = max(addr, base)
            hi = min(addr + size, base + span)
            pos = lo
            while pos < hi:
                n = min(hi - pos, 16 << 20)
                data = read(h, pos, n)
                if data:
                    f.seek(pos - base)
                    f.write(data)
                    total += len(data)
                pos += n
    print(f"dumped {total / (1 << 20):.1f} MiB of committed guest memory -> {out}")


if __name__ == "__main__":
    main()
