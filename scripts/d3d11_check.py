"""Create shaders on a real D3D11 hardware device (ctypes) to catch blobs the driver rejects."""
import ctypes

_d3d11 = ctypes.WinDLL("d3d11.dll")
_dev = None


def _device():
    global _dev
    if _dev is None:
        dev, ctx, fl = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint()
        hr = _d3d11.D3D11CreateDevice(None, 1, None, 0, None, 0, 7, ctypes.byref(dev),
                                      ctypes.byref(fl), ctypes.byref(ctx))
        if hr < 0:
            raise OSError(f"D3D11CreateDevice failed 0x{hr & 0xFFFFFFFF:08X}")
        _dev = dev
    return _dev


def _vt(ptr, i, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[i])


def create(stage, blob):
    """Returns None when the device accepts the shader, else an error string."""
    dev = _device()
    idx = 12 if stage == "vs" else 15          # CreateVertexShader / CreatePixelShader
    out = ctypes.c_void_p()
    hr = _vt(dev, idx, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
             ctypes.POINTER(ctypes.c_void_p))(dev, blob, len(blob), None, ctypes.byref(out))
    if hr < 0 or not out.value:
        return f"Create{'Vertex' if stage == 'vs' else 'Pixel'}Shader 0x{hr & 0xFFFFFFFF:08X}"
    _vt(out.value, 2)(out.value)
    return None
