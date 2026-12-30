"""Collect host pressure, swap and process-footprint evidence around a gate run."""

import ctypes
import os
import re
import subprocess
import sys
import threading
import time


def isolated():
    pid = os.getenv("BUILD_ROUTER_PID", "")
    if os.getenv("QUENCH_SLOT") != "exclusive" or not pid.isdecimal() or not int(pid):
        raise RuntimeError("use quench-build benchmark --consumers-paused --")
    os.kill(int(pid), 0)
    if subprocess.run(["pgrep", "-x", "quench-server"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("cannot confirm that quench-server stopped")


def thermal():
    # NSProcessInfo.thermalState without opening a GPU device.
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    lib.objc_getClass.argtypes, lib.objc_getClass.restype = [ctypes.c_char_p], ptr
    lib.sel_registerName.argtypes, lib.sel_registerName.restype = [ctypes.c_char_p], ptr
    send = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", lib))
    state = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", lib))
    info = send(lib.objc_getClass(b"NSProcessInfo"), lib.sel_registerName(b"processInfo"))
    if not info:
        raise RuntimeError("NSProcessInfo unavailable")
    return state(info, lib.sel_registerName(b"thermalState"))


def _pages(stats, field):
    match = re.search(rf"^{field}:[ \t]+([0-9]+)\.?$", stats, re.MULTILINE)
    if not match:
        raise RuntimeError(f"cannot read {field} from vm_stat")
    return int(match[1])


def limit_bytes(footprint=0):
    """Bound process footprint before timing, leaving room for macOS and other apps."""
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    stats = subprocess.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of ([0-9]+) bytes", stats)
    if not page or int(page[1]) not in (4096, 16384) or memory <= 0 or memory % int(page[1]):
        raise RuntimeError("invalid physical memory or vm_stat page size")
    # Match qd_memory_elsewhere: file-backed pages can be reclaimed. Exclude
    # the benchmark itself when sampling a server with weights already loaded.
    held = (_pages(stats, "Anonymous pages") + _pages(stats, "Pages occupied by compressor")
            - _pages(stats, "Pages purgeable")) * int(page[1])
    if held < 0 or type(footprint) is not int or not 0 <= footprint <= memory:
        raise RuntimeError("invalid memory usage")
    available = memory - memory // 8 - max(0, held - footprint)
    if available <= 0:
        raise RuntimeError("no benchmark headroom left after other applications")
    # Preserve the 28 GiB ceiling on a 48 GiB Mac, scaled to installed RAM.
    return min(memory * 7 // 12, available)


def footprint_ok(peak, limit):
    return type(peak) is int and type(limit) is int and 0 < peak <= limit


def host_state():
    swaps = _pages(subprocess.check_output(["vm_stat"], text=True), "Swapouts")
    level = int(
        subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
        )
    )
    if level <= 0:
        raise RuntimeError("invalid memory pressure level")
    return level, swaps


def wait_for_idle_memory(timeout=90):
    """Give checkpoint verification I/O time to settle before paired timing."""
    deadline = time.monotonic() + timeout
    prior = host_state()
    stable = 0
    while time.monotonic() < deadline:
        time.sleep(1)
        sample = host_state()
        stable = stable + 1 if sample == prior and sample[0] == 1 else 0
        if stable >= 8:
            return
        prior = sample
    raise RuntimeError("host memory did not settle before the timing window")


class _MemoryLimit(RuntimeError):
    """A valid sample outside the permitted measurement window."""


class MemoryProbe:
    def __init__(self, footprint):
        self.footprint = footprint
        self.stop = threading.Event()
        self.failed = None
        self.peak = 0
        self.count = 0
        self.max_pressure = None
        self.limit_hit = False
        self.limit = None
        self.swapout_delta = None

    def sample(self):
        level, swaps = host_state()
        self.max_pressure = max(self.max_pressure or 0, level)
        self.swapout_delta = swaps - self.initial
        current = self.footprint()
        if type(current) is not int or current <= 0:
            raise RuntimeError(f"invalid footprint={current}")
        if self.limit is None:
            self.limit = limit_bytes(current)
        self.peak = max(self.peak, current)
        self.count += 1
        if self.max_pressure != 1 or level != 1 or swaps != self.initial or current > self.limit:
            failure = _MemoryLimit(
                f"pressure={self.max_pressure}, swapout delta={self.swapout_delta}, "
                f"footprint={current}, limit={self.limit}"
            )
            # An accuracy run can continue after a valid out-of-bounds sample.
            # Keep watching for later peaks and actual sampling failures.
            first = not self.limit_hit
            self.limit_hit = True
            if os.environ.get("QUENCH_ALLOW_PRESSURE") != "1":
                raise failure
            if first:
                print(f"memory probe: {failure} (allowed)", file=sys.stderr)

    def report(self):
        return {
            "footprint_limit_bytes": self.limit,
            "normal_pressure": self.max_pressure == 1,
            "host_swapout_delta": self.swapout_delta,
            "memory_window_valid": self.count > 0 and not self.limit_hit and self.failed is None,
        }

    def watch(self):
        try:
            while not self.stop.wait(0.5):
                self.sample()
        except Exception as exc:
            # A callback failure on this thread must invalidate the caller's
            # result even when both endpoint samples happen to succeed.
            self.failed = exc

    def __enter__(self):
        self.max_pressure, self.initial = host_state()
        self.sample()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def check(self):
        if self.failed is not None:
            raise RuntimeError(f"invalid measurement window: {self.failed}") from self.failed

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        if exc is None:
            self.check()
            try:
                self.sample()
            except RuntimeError as failed:
                self.failed = failed
                self.check()
