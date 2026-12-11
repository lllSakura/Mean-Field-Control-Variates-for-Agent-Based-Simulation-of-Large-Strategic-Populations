"""Optional, Windows only: disable EcoQoS power throttling of the current process and thread.
On other platforms, or if the call fails, this is a no-op. It does not affect any result."""
import sys

def unthrottle():
    if not sys.platform.startswith('win'):
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        class S(ctypes.Structure): _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]
        k.GetCurrentProcess.restype = wintypes.HANDLE; k.GetCurrentThread.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        s = S(1, 1 | 4, 0); a = k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))
        t = S(1, 1, 0); b = k.SetThreadInformation(k.GetCurrentThread(), 3, ctypes.byref(t), ctypes.sizeof(t))
        return a, b
    except Exception as e:
        return str(e)
