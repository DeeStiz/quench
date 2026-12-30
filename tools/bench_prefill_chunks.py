"""Compare real 64K Qwen4 tool calls with two prefill sizes on a pinned server."""

import argparse
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from measure_tool import measure
from memory_probe import MemoryProbe, limit_bytes
from pin_check import digest, verify_gate_bundle

TOOLS = Path(__file__).resolve().parent


def wait_nominal(thermal, seconds):
    now = time.monotonic()
    deadline = now + 120
    nominal_since = None
    while True:
        if thermal():
            nominal_since = None
        else:
            if nominal_since is None:
                nominal_since = now
            if now - nominal_since >= seconds:
                return True
        if now >= deadline:
            return False
        time.sleep(min(0.5, deadline - now))
        now = time.monotonic()


def measure_arm(folder, port, key, body, width, thermal, footprint, timeline, capture=False):
    thermal_samples = []

    def sample_footprint():
        thermal_samples.append(thermal())
        return footprint()

    mem = MemoryProbe(sample_footprint)
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    row = {"step": width, "thermal": [], "power": power}
    error = None
    try:
        with timeline, mem:
            row["thermal"].append(thermal())
            row.update(measure(port, key, body))
            row["thermal"].append(thermal())
        chunks = json.loads((folder / "schedule.json").read_bytes())
        row["actual_chunks"] = chunks
        if row["usage"]["prompt_tokens_details"]["cached_tokens"] or sum(chunks) != 65536:
            raise ValueError("expected a cold 64K prompt")
        config = [json.loads(line) for line in
                  (folder / "schedule.scheduler.jsonl").read_text().splitlines()]
        row["scheduler_config"] = config
        if not config or any(entry["configured_before_alignment"] != width for entry in config):
            raise ValueError("scheduler did not initialize with the requested chunk limit")
        if any(type(count) is not int or not 0 < count <= width for count in chunks):
            raise ValueError("observed chunk outside the requested limit")
        row["max_observed_chunk"] = max(chunks)
        if capture and width not in chunks:
            raise ValueError(f"activation capture has no {width}-row chunk")
    except BaseException as exc:
        error = exc
        raise
    finally:
        row.update(
            peak_process_bytes=mem.peak, memory_samples=mem.count,
            max_pressure=mem.max_pressure, **mem.report(),
            max_sampled_thermal=max(thermal_samples + row["thermal"], default=None),
        )
        row["eligible"] = (error is None and row["max_sampled_thermal"] == 0
                           and row["memory_window_valid"]
                           and "AC Power" in row["power"])
        if error is not None:
            row["error"] = str(error.__cause__ or error) or type(error).__name__
        receipt = "rejected.json" if error is not None else "result.json"
        (folder / receipt).write_text(json.dumps(row, indent=2) + "\n")
    print(width, chunks, round(row["ttft_s"], 3), row["thermal"],
          round(mem.peak / 2**30, 2), flush=True)
    return row


def run_arm(args, folder, width, thermal):
    from omlx.utils.proc_memory import get_phys_footprint

    folder.mkdir()
    body = json.loads((args.bundle / "64k-request.json").read_bytes())
    wheel, = (args.bundle / "wheels").glob("*.whl")
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        scratch = Path(scratch)
        base = scratch / "base"
        base.mkdir()
        models = scratch / "models"
        models.mkdir()
        (models / args.model.name).symlink_to(args.model)
        settings = json.loads((args.bundle / "benchmark-settings.json").read_bytes())
        settings["cache"]["ssd_cache_dir"] = str(scratch / "ssd")
        (base / "settings.json").write_text(json.dumps(settings))
        shutil.copyfile(args.bundle / "model_settings.json", base / "model_settings.json")
        key = secrets.token_hex(32)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        schedule = folder / "schedule.json"
        cmd = [sys.executable, str(TOOLS / "reference_server.py"), "--wheel", str(wheel),
               "--prefill-step", str(width), "--chunk-schedule", str(schedule)]
        if args.command_times:
            library = args.device.resolve().with_name("command_times.dylib")
            cmd.extend(["--command-times", str(library), str(folder / "gpu.csv")])
        if args.trace or args.command_times:
            cmd.extend(["--ple-times", str(folder / "ple.jsonl")])
        if args.capture:
            cmd.extend(["--activations", str(folder / "chunks"), "--layers", "0"])
        guard_gib = limit_bytes() >> 30
        if not guard_gib:
            raise RuntimeError("less than 1 GiB available for the reference server")
        cmd.extend(["--", "serve", "--headless", "--host", "127.0.0.1", "--port",
                    str(port), "--base-path", str(base), "--model-dir", str(models),
                    "--memory-guard-gb", str(guard_gib)])
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        url = f"http://127.0.0.1:{port}"
        with (folder / "server.log").open("w") as log:
            proc = subprocess.Popen(cmd, env=dict(os.environ, OMLX_API_KEY=key),
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 120
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        with urlopen(Request(url + "/health", headers=headers), timeout=3):
                            break
                    except (TimeoutError, URLError):
                        time.sleep(0.5)
                else:
                    raise RuntimeError(f"server startup failed, see {folder}/server.log")
                warmup = {"model": body["model"], "messages": [{"role": "user",
                           "content": "Say hello."}], "temperature": 0, "max_tokens": 4}
                with urlopen(Request(url + "/v1/chat/completions", headers=headers,
                                     data=json.dumps(warmup).encode()), timeout=120) as res:
                    res.read()
                if not wait_nominal(thermal, args.nominal_seconds):
                    row = {"step": width, "eligible": False, "thermal_wait_timeout": True}
                    (folder / "rejected.json").write_text(json.dumps(row) + "\n")
                    return row
                schedule.with_suffix(".start").touch(exist_ok=False)
                timeline = nullcontext()
                if args.trace:
                    from request_timeline import capture
                    timeline = capture(proc.pid, folder / "cold.trace")
                row = measure_arm(folder, port, key, body, width, thermal,
                                  lambda: get_phys_footprint(proc.pid), timeline, args.capture)
            finally:
                schedule.with_suffix(".start").unlink(missing_ok=True)
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    if args.command_times:
        from request_timeline import command_summary
        summary = command_summary(folder, row)
        (folder / "intervals.json").write_text(json.dumps(summary, indent=2) + "\n")
    return row



def run_pairs(args, thermal):
    clean = 0
    with (args.output / "pairs.jsonl").open("x") as attempts:
        for pair in range(1, args.pairs + 1):
            order = args.widths if pair % 2 else list(reversed(args.widths))
            for retry in range(args.thermal_retries + 1):
                suffix = f"-retry-{retry}" if retry else ""
                arms = []
                for width in order:
                    folder = args.output / f"pair-{pair}{suffix}-{width}"
                    row = run_arm(args, folder, width, thermal)
                    if "power" in row and "AC Power" not in row["power"]:
                        raise RuntimeError(f"AC power changed in {folder}")
                    arms.append({"folder": folder.name, "step": width, "eligible": row["eligible"],
                                 "ttft_s": row.get("ttft_s")})
                eligible = all(arm["eligible"] for arm in arms)
                print(json.dumps({"pair": pair, "attempt": retry + 1,
                                  "arms": arms, "eligible": eligible}),
                      file=attempts, flush=True)
                if eligible:
                    clean += 1
                    break
    if clean != args.pairs:
        raise RuntimeError(f"only {clean}/{args.pairs} nominal pairs; see {attempts.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("device", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", action="store_true", help="save layer 0 fixtures")
    group.add_argument("--command-times", action="store_true", help="record completed GPU command buffer times and host PLE intervals")
    group.add_argument("--trace", action="store_true", help="record a Metal System Trace")
    parser.add_argument("--widths", nargs="+", type=int, choices=(2048, 4096), default=[2048, 4096])
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--nominal-seconds", type=int, default=0,
                        help="continuous nominal thermal state required after warmup (0 to 120)")
    parser.add_argument("--thermal-retries", type=int, default=0,
                        help="extra attempts per pair after a thermal exclusion")
    args = parser.parse_args()
    if args.pairs < 1 or len(set(args.widths)) != len(args.widths):
        parser.error("pairs must be positive and widths distinct")
    if not 0 <= args.nominal_seconds <= 120 or args.thermal_retries < 0:
        parser.error("nominal-seconds must be 0 to 120 and thermal-retries nonnegative")
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.model = args.model.resolve()
    args.bundle = args.bundle.resolve()
    identity = verify_gate_bundle(args.model, args.bundle)
    inventory = json.loads((args.bundle / "sha256.json").read_bytes())
    files = ("benchmark-settings.json", "model_settings.json", "64k-request.json")
    hashes = {name: digest(args.bundle / name) for name in files}
    if any(hashes[name] != inventory[name] for name in files):
        raise ValueError("request or server settings differ from the pinned run")
    thermal = ctypes.CDLL(str(args.device.resolve())).stage_thermal
    args.output.mkdir(parents=True)
    protocol = {"reference_commit": identity["reference_commit"],
                "wheel_sha256": identity["wheel_sha256"], "files_sha256": hashes}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    run_pairs(args, thermal)


if __name__ == "__main__":
    main()
