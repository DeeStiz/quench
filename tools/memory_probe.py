"""Collect host pressure, swap and process-footprint evidence around a gate run."""

import os
import subprocess
import sys
import threading
import time


def host_state():
    lines = subprocess.check_output(["vm_stat"], text=True).splitlines()
    swaps = int(
        next(
            line.split(":")[1].strip().rstrip(".")
            for line in lines
            if line.startswith("Swapouts:")
        )
    )
    level = int(
        subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
        )
    )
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
        self.swapout_delta = None

    def sample(self):
        level, swaps = host_state()
        self.max_pressure = max(self.max_pressure or 0, level)
        self.swapout_delta = swaps - self.initial
        current = self.footprint()
        self.peak = max(self.peak, current)
        self.count += 1
        if not current > 0:
            raise RuntimeError(f"invalid footprint={current}")
        if level != 1 or swaps != self.initial or current > 28 * 2**30:
            raise _MemoryLimit(
                f"pressure={level}, swapout delta={swaps - self.initial}, footprint={current}"
            )

    def watch(self):
        try:
            while not self.stop.wait(0.5):
                self.sample()
        except Exception as exc:
            # A callback failure on this thread must invalidate the caller's
            # result even when both endpoint samples happen to succeed.
            self.failed = exc

    def __enter__(self):
        _, self.initial = host_state()
        self.sample()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def check(self):
        # QUENCH_ALLOW_PRESSURE=1: report memory pressure and swapping on
        # stderr instead of failing, for runs judged by their values (accuracy
        # checks) rather than their timing.
        if self.failed is not None:
            if isinstance(self.failed, _MemoryLimit) and os.environ.get("QUENCH_ALLOW_PRESSURE") == "1":
                print(f"memory probe: {self.failed} (allowed)", file=sys.stderr)
                return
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
