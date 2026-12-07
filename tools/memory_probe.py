"""Collect host pressure, swap and process-footprint evidence around a gate run."""

import subprocess
import threading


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


class MemoryProbe:
    def __init__(self, footprint):
        self.footprint = footprint
        self.stop = threading.Event()
        self.failed = None
        self.peak = 0
        self.count = 0

    def sample(self):
        level, swaps = host_state()
        current = self.footprint()
        self.peak = max(self.peak, current)
        self.count += 1
        if level != 1 or swaps != self.initial or not 0 < current <= 28 * 2**30:
            raise RuntimeError(
                f"pressure={level}, swapout delta={swaps - self.initial}, footprint={current}"
            )

    def watch(self):
        try:
            while not self.stop.wait(0.5):
                self.sample()
        except (
            OSError,
            IndexError,
            RuntimeError,
            StopIteration,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            self.failed = exc

    def __enter__(self):
        _, self.initial = host_state()
        self.sample()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def check(self):
        if self.failed is not None:
            raise RuntimeError("invalid measurement window") from self.failed

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        if exc is None:
            self.check()
            self.sample()
