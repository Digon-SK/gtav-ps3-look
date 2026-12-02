"""HLSL compile / disassemble through the system d3dcompiler_47.dll (ctypes)."""
import ctypes
import ctypes.wintypes as wt

_d3d = ctypes.WinDLL("d3dcompiler_47.dll")

OPT3 = 1 << 15


class _Blob:
    def __init__(self, ptr):
        self.ptr = ptr

    def _vt(self, i, restype, *argtypes):
        vtbl = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[i])

    def data(self):
        p = self._vt(3, ctypes.c_void_p)(self.ptr)
        n = self._vt(4, ctypes.c_size_t)(self.ptr)
        return ctypes.string_at(p, n)

    def release(self):
        self._vt(2, ctypes.c_ulong)(self.ptr)


_d3d.D3DCompile.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, wt.UINT, wt.UINT,
                            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
_d3d.D3DCompile.restype = ctypes.c_long
_d3d.D3DDisassemble.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.UINT, ctypes.c_char_p,
                                ctypes.POINTER(ctypes.c_void_p)]
_d3d.D3DDisassemble.restype = ctypes.c_long


class CompileError(Exception):
    pass


def compile_hlsl(src: str, target: str, name="shader", entry="main", flags=OPT3) -> bytes:
    b = src.encode("utf-8")
    code, err = ctypes.c_void_p(), ctypes.c_void_p()
    hr = _d3d.D3DCompile(b, len(b), name.encode(), None, None, entry.encode(), target.encode(),
                         flags, 0, ctypes.byref(code), ctypes.byref(err))
    msg = ""
    if err.value:
        eb = _Blob(err.value)
        msg = eb.data().decode("latin1", "replace")
        eb.release()
    if hr < 0 or not code.value:
        raise CompileError(msg.strip() or f"hr=0x{hr & 0xFFFFFFFF:08X}")
    cb = _Blob(code.value)
    out = cb.data()
    cb.release()
    return out


def disassemble(blob: bytes, flags: int = 0) -> str:
    """flags: 0x80 = D3D_DISASM_PRINT_HEX_LITERALS (exact literal bits)."""
    out = ctypes.c_void_p()
    hr = _d3d.D3DDisassemble(blob, len(blob), flags, None, ctypes.byref(out))
    if hr < 0:
        raise CompileError(f"disassemble hr=0x{hr & 0xFFFFFFFF:08X}")
    b = _Blob(out.value)
    s = b.data().decode("latin1", "replace")
    b.release()
    return s
