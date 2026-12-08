"""Bracket a client request with an Instruments Metal System Trace of its server."""

import ctypes
import json
import select
import signal
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def capture(pid, path):
    """Wait for Instruments to start before yielding. Keep GPU scheduling unchanged."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    notification = "quench.timeline." + uuid.uuid4().hex
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    fd = ctypes.c_int()
    token = ctypes.c_int()
    if system.notify_register_file_descriptor(
        notification.encode(), ctypes.byref(fd), 0, ctypes.byref(token)
    ):
        raise RuntimeError("unable to subscribe to the Instruments start notification")
    try:
        with path.with_suffix(".xctrace.log").open("x") as log:
            proc = subprocess.Popen([
                "xcrun", "xctrace", "record", "--template", "Metal System Trace",
                "--output", str(path), "--attach", str(pid), "--no-prompt",
                "--notify-tracing-started", notification,
            ], stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 45
                while not select.select([fd.value], [], [], 0.2)[0]:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Instruments did not start; see {log.name}")
                clock = {"pid": pid, "begin_unix_ns": time.time_ns()}
                try:
                    yield
                finally:
                    clock["end_unix_ns"] = time.time_ns()
                    path.with_suffix(".clock.json").write_text(json.dumps(clock) + "\n")
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                try:
                    rc = proc.wait(120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
                if rc or not path.is_dir():
                    raise RuntimeError(f"Instruments ended with {rc}; see {log.name}")
    finally:
        system.notify_cancel(token)


def record_ple(path):
    """Record host gather and row assembly spans, including prefetch-worker work."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding

    # The trace uses wall time for cross-process alignment. A single append per
    # span occurs after timing and never asks MLX to evaluate an array.
    def wrapper(method):
        def timed(self, *args, **kwargs):
            begin = time.time_ns()
            result = method(self, *args, **kwargs)
            end = time.time_ns()
            with path.open("a") as f:
                print(json.dumps([method.__name__, begin, end]), file=f)
            return result

        return timed

    for name in ("_gather_owned", "_assemble", "_assemble_small", "_gather_per_shard"):
        original = getattr(DiskBackedShardedEmbedding, name)
        setattr(DiskBackedShardedEmbedding, name, wrapper(original))


def union(intervals, begin, end):
    """Return disjoint, clipped half-open intervals in timestamp order."""
    merged = []
    for left, right in sorted(intervals):
        left, right = max(left, begin), min(right, end)
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def total(intervals):
    return sum(right - left for left, right in intervals)


def summarize(trace):
    """Intersect target GPU work and host PLE calls with the client interval."""
    import tempfile
    import xml.etree.ElementTree as ET
    from collections import Counter
    from datetime import datetime

    clock = json.loads(trace.with_suffix(".clock.json").read_bytes())
    folder = trace.parent
    result = folder / "result.json"
    if result.exists():
        result = json.loads(result.read_bytes())
    else:
        result = {}
    client_start = result.get("request_started_unix_ns")
    begin = client_start or clock["begin_unix_ns"]
    end = (begin + round(result["ttft_s"] * 1e9)
           if client_start else clock["end_unix_ns"])
    if not clock["begin_unix_ns"] <= begin < end <= clock["end_unix_ns"]:
        raise ValueError("client interval is outside the recorded bracket")

    with tempfile.TemporaryDirectory(dir=folder) as temp:
        toc = Path(temp) / "toc.xml"
        table = Path(temp) / "gpu.xml"
        export = ["xcrun", "xctrace", "export", "--input", str(trace)]
        subprocess.run([*export, "--toc", "--output", str(toc)], check=True,
                       stdout=subprocess.DEVNULL)
        run = ET.parse(toc).find("./run")
        start_date = run.findtext("./info/summary/start-date")
        # Instruments exports the run origin at millisecond precision.
        trace_start = round(datetime.fromisoformat(start_date).timestamp() * 1000) * 1_000_000
        xpath = f'/trace-toc/run[@number="{run.get("number")}"]/data/table[@schema="metal-gpu-intervals"]'
        subprocess.run([*export, "--xpath", xpath, "--output", str(table)],
                       check=True, stdout=subprocess.DEVNULL)
        gpu = []
        labels = Counter()
        refs = {}
        columns = {}
        seen = 0
        for _, elem in ET.iterparse(table):
            if elem.tag == "schema":
                columns = {col.findtext("mnemonic"): i for i, col in enumerate(elem.findall("col"))}
            elif elem.tag == "row":
                # xctrace interns values with IDs. PIDs and durations can be
                # defined in unrelated rows before a target row references them.
                for obj in elem.iter():
                    if "id" in obj.attrib:
                        refs[obj.get("id")] = obj.get("fmt"), obj.text

                def cell(name):
                    obj = elem[columns[name]]
                    key = obj.get("ref", obj.get("id"))
                    return refs.get(key, (None, None))

                process = cell("process")[0] or ""
                if process.endswith(f'({clock["pid"]})') and cell("state")[0] == "Active":
                    left = trace_start + int(cell("start")[1])
                    right = left + int(cell("duration")[1])
                    if right > begin and left < end:
                        seen += 1
                        gpu.append((left, right))
                        label = cell("event-label")[0] or ""
                        labels[label.split("  (")[0]] += 1
                elem.clear()
    report = overlaps(folder, gpu, begin, end)
    report.update(
        pid=clock["pid"], clock_resolution_ms=1, gpu_source="active_encoder_intervals",
        window="first_correct_tool_delta" if client_start else "instrumentation_bracket",
        active_interval_count=seen, common_encoder_labels=labels.most_common(5),
    )
    return report


def overlaps(folder, gpu, begin, end):
    active = union(gpu, begin, end)
    if not active:
        raise ValueError("no target GPU intervals overlap the measurement")
    report = {
        "elapsed_s": (end - begin) / 1e9, "gpu_window_s": total(active) / 1e9,
        "outside_gpu_window_s": (end - begin - total(active)) / 1e9,
    }
    ple_path = folder / "ple.jsonl"
    if ple_path.exists():
        ple = [(left, right) for _, left, right in
               (json.loads(line) for line in ple_path.read_text().splitlines())]
        spans = union(ple, begin, end)
        combined = total(union([*active, *spans], begin, end))
        report.update(
            ple_host_s=total(spans) / 1e9,
            ple_overlapping_gpu_window_s=(total(spans) + total(active) - combined) / 1e9,
            ple_outside_gpu_window_s=(combined - total(active)) / 1e9,
            neither_ple_nor_gpu_window_s=(end - begin - combined) / 1e9,
        )
    return report


def command_summary(folder, result):
    begin = result["request_started_unix_ns"]
    end = begin + round(result["ttft_s"] * 1e9)
    # The GPUStartTime..GPUEndTime envelope of a buffer can include internal
    # idle or preemption. It is a timing bound, not a per-shader activity metric.
    with (folder / "gpu.csv").open() as stream:
        gpu = [tuple(map(int, line.split(","))) for line in stream]
    report = overlaps(folder, gpu, begin, end)
    report.update(gpu_source="completed_command_buffer_envelopes",
                  window="first_correct_tool_delta",
                  buffer_count=sum(left < end and right > begin for left, right in gpu))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="an Instruments .trace or a --command-times arm directory")
    path = parser.parse_args().path
    if path.suffix == ".trace":
        report = summarize(path)
    else:
        report = command_summary(path, json.loads((path / "result.json").read_bytes()))
    print(json.dumps(report, indent=2))
