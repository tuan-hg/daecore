"""Windows error-dialog policy for every package entry; stdlib only.

The stub (`_daecore_entry`) and the relay carry identical standalone copies,
because neither may import this package; a parity test keeps the three equal.
"""
import os


def suppress_windows_error_dialogs() -> None:
    """Set the process policy before child creation; descendants inherit it."""
    if os.name != 'nt':
        return
    import ctypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetErrorMode.restype = ctypes.c_uint
    kernel.SetErrorMode.argtypes = [ctypes.c_uint]
    kernel.SetErrorMode.restype = ctypes.c_uint
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX.
    required = 0x0001 | 0x0002 | 0x8000
    mode = kernel.GetErrorMode()
    if mode & required != required:
        kernel.SetErrorMode(mode | required)
