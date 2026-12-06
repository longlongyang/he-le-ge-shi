"""
Windows-specific utilities (pure ctypes + optional pywin32):
  - Per-Monitor DPI Awareness V2 (pixel-exact overlay alignment on 100%~200% scaling)
  - High-speed read-only GDI BitBlt screen capture (multi-monitor safe)
  - Click-through + capture-excluded transparent overlay window styling
    (WS_EX_TRANSPARENT | WS_EX_NOACTIVATE + WDA_EXCLUDEFROMCAPTURE)
  - WeChat Mini-Game / phone-mirror window discovery
  - Global hotkey registration (RegisterHotKey / UnregisterHotKey)
"""
from __future__ import annotations

import ctypes
import platform
from ctypes import wintypes
from typing import List, Optional, Tuple

import cv2
import numpy as np

IS_WINDOWS = platform.system() == "Windows"

# Win32 constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000

VK_F5 = 0x74
VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78
VK_LEFT = 0x25
VK_RIGHT = 0x27

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
GA_ROOT = 2


if IS_WINDOWS:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32
    try:
        shcore = ctypes.windll.shcore
    except OSError:
        shcore = None

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]

    # Set proper pointer sizes for 64-bit Windows
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        _GetWindowLongPtr = user32.GetWindowLongPtrW
        _SetWindowLongPtr = user32.SetWindowLongPtrW
        _LONG_PTR = ctypes.c_longlong
    else:
        _GetWindowLongPtr = user32.GetWindowLongW
        _SetWindowLongPtr = user32.SetWindowLongW
        _LONG_PTR = ctypes.c_long

    _GetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int]
    _GetWindowLongPtr.restype = _LONG_PTR
    _SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, _LONG_PTR]
    _SetWindowLongPtr.restype = _LONG_PTR

    user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    user32.WindowFromPoint.argtypes = [POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness so physical & screen coords align."""
    if not IS_WINDOWS:
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)-4
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        if shcore is not None:
            shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
            return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


def get_virtual_screen_rect() -> Tuple[int, int, int, int]:
    """Return (x, y, width, height) of the entire virtual desktop in physical pixels."""
    if not IS_WINDOWS:
        return (0, 0, 1920, 1080)
    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    return (vx, vy, vw, vh)


def capture_region_bgr(x: int, y: int, w: int, h: int) -> Optional[np.ndarray]:
    """
    Fast read-only screen capture of physical rectangle (x, y, w, h) as BGR uint8 numpy array.
    Uses Win32 GDI BitBlt (~1-8ms) with Pillow ImageGrab fallback.
    """
    if w <= 0 or h <= 0:
        return None
    if not IS_WINDOWS:
        return None

    hwnd_desktop = user32.GetDesktopWindow()
    hdc_screen = user32.GetWindowDC(hwnd_desktop)
    if not hdc_screen:
        return _capture_fallback_pil(x, y, w, h)

    hdc_mem = None
    hbm = None
    old_obj = None
    try:
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        hbm = gdi32.CreateCompatibleBitmap(hdc_screen, int(w), int(h))
        old_obj = gdi32.SelectObject(hdc_mem, hbm)

        ok = gdi32.BitBlt(hdc_mem, 0, 0, int(w), int(h), hdc_screen, int(x), int(y), SRCCOPY)
        if not ok:
            return _capture_fallback_pil(x, y, w, h)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = int(w)
        bmi.bmiHeader.biHeight = -int(h)  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf = np.empty((int(h), int(w), 4), dtype=np.uint8)
        lines = gdi32.GetDIBits(
            hdc_mem,
            hbm,
            0,
            int(h),
            buf.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
        )
        if lines == 0:
            return _capture_fallback_pil(x, y, w, h)
        # Convert BGRA -> contiguous BGR
        return np.ascontiguousarray(buf[:, :, :3])
    finally:
        if old_obj is not None and hdc_mem:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbm:
            gdi32.DeleteObject(hbm)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(hwnd_desktop, hdc_screen)


def _capture_fallback_pil(x: int, y: int, w: int, h: int) -> Optional[np.ndarray]:
    try:
        from PIL import ImageGrab
        im = ImageGrab.grab(bbox=(int(x), int(y), int(x + w), int(y + h)), all_screens=True)
        arr = np.array(im)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def capture_full_screen_bgr() -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
    """Capture the entire virtual desktop. Returns (img_bgr, (vx, vy, vw, vh))."""
    rect = get_virtual_screen_rect()
    img = capture_region_bgr(*rect)
    return img, rect


def configure_overlay_window(hwnd: int, exclude_from_capture: bool = True) -> bool:
    """
    Make a Win32/Qt window truly click-through, non-activating, topmost,
    and invisible to screen capture (WDA_EXCLUDEFROMCAPTURE) so live auto-advance
    reads the clean game board underneath without seeing our own overlay boxes!
    """
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        ex_style = _GetWindowLongPtr(hwnd, GWL_EXSTYLE)
        new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        _SetWindowLongPtr(hwnd, GWL_EXSTYLE, new_style)
    except Exception:
        pass

    excluded = False
    if exclude_from_capture:
        try:
            user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
            excluded = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
        except Exception:
            excluded = False
    return excluded


def find_game_windows() -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """
    Find visible candidate PC WeChat Mini-Game (or phone mirror) windows.
    Returns list of (title, (x, y, w, h)) in physical screen pixels, prioritized by relevance.
    """
    if not IS_WINDOWS:
        return []

    keywords = ["羊了个羊", "合了个十", "干了个饭", "微信小游戏", "小程序", "scrcpy", "WeChat"]
    results: List[Tuple[int, str, Tuple[int, int, int, int]]] = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        if user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        priority = 0
        for idx, kw in enumerate(keywords):
            if kw.lower() in title.lower():
                priority = 100 - idx * 10
                break
        if priority == 0:
            return True

        rc = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rc)):
            return True
        w = rc.right - rc.left
        h = rc.bottom - rc.top
        if w < 220 or h < 350:
            return True
        # Bonus for portrait-ish mini-game aspect ratio
        aspect = w / float(h)
        if 0.38 <= aspect <= 0.85:
            priority += 20
        results.append((priority, title, (int(rc.left), int(rc.top), int(w), int(h))))
        return True

    user32.EnumWindows(EnumWindowsProc(_callback), 0)
    results.sort(key=lambda item: item[0], reverse=True)
    return [(title, rect) for _, title, rect in results]


def register_hotkey(hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        return bool(user32.RegisterHotKey(hwnd, hotkey_id, modifiers | MOD_NOREPEAT, vk))
    except Exception:
        return False


def unregister_hotkey(hwnd: int, hotkey_id: int) -> None:
    if not IS_WINDOWS or not hwnd:
        return
    try:
        user32.UnregisterHotKey(hwnd, hotkey_id)
    except Exception:
        pass


def get_cursor_pos() -> Tuple[int, int]:
    """Return current physical cursor position (x, y)."""
    if not IS_WINDOWS:
        return (0, 0)
    pt = POINT()
    if user32.GetCursorPos(ctypes.byref(pt)):
        return (int(pt.x), int(pt.y))
    return (0, 0)


def _send_mouse_input(dx: int, dy: int, flags: int) -> bool:
    if not IS_WINDOWS:
        return False
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    return bool(sent == 1)


def mouse_move_abs(px: float, py: float, vrect: Optional[Tuple[int, int, int, int]] = None) -> bool:
    """Move cursor to physical screen pixel (px, py) using Win32 SendInput (multi-monitor safe)."""
    if not IS_WINDOWS:
        return False
    vx, vy, vw, vh = vrect if vrect is not None else get_virtual_screen_rect()
    nx = int(round((px - vx) * 65535.0 / max(1, vw - 1)))
    ny = int(round((py - vy) * 65535.0 / max(1, vh - 1)))
    nx = max(0, min(65535, nx))
    ny = max(0, min(65535, ny))
    return _send_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)


def mouse_left_down() -> bool:
    return _send_mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN)


def mouse_left_up() -> bool:
    return _send_mouse_input(0, 0, MOUSEEVENTF_LEFTUP)


def focus_window_at(px: float, py: float) -> bool:
    """Bring the top-level window underneath physical screen coordinate (px, py) to foreground."""
    if not IS_WINDOWS:
        return False
    try:
        pt = POINT(int(round(px)), int(round(py)))
        hwnd = user32.WindowFromPoint(pt)
        if not hwnd:
            return False
        root = user32.GetAncestor(hwnd, GA_ROOT)
        target = root if root else hwnd
        return bool(user32.SetForegroundWindow(target))
    except Exception:
        return False

