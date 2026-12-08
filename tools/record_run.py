"""Keep one immutable directory per kernel gate, numerical trace, or dispatch profile."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = {
    "gate": "bench_stages",
    "burst": "burst_stages",
    "layers": "bench_layers",
    "delta": "trace_delta",
    "sparse": "profile_sparse",
    "remaining": "trace_remaining",
    "hardware": "profile_hardware",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, values):
    with path.open("x") as f:
        print(json.dumps(values, indent=2), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("kind", choices=DRIVERS)
    p.add_argument("label", help="short name for this candidate")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument(
        "options",
        nargs=argparse.REMAINDER,
        help="driver options such as --offsets and --trials",
    )
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", a.label):
        p.error("invalid run label")
    a.archive.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    out = Path(
        mkdtemp(dir=a.archive.resolve(), prefix=f"{now:%Y%m%dT%H%M%SZ}-{a.label}-")
    )
    print(out, flush=True)
    source = out / "source"
    # Retain the exact benchmark implementation, including uncommitted candidates.
    paths = [
        ROOT / "Makefile",
        *sorted((ROOT / "src").glob("*.metal")),
        *sorted((ROOT / "src").glob("*.h")),
        ROOT / "src/stage_device.m",
        *(
            ROOT / "tools" / (name + ".py")
            for name in (
                *DRIVERS.values(),
                "pin_check",
                "prefill_hooks",
                "stage_replay",
                "native_stages",
                "memory_probe",
                "capture_inputs",
                "record_run",
            )
        ),
    ]
    for path in paths:
        dest = source / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    (out / "build").mkdir()
    artifacts = []
    for name in ("stage_device.dylib", "stages.metallib"):
        artifacts.append(Path(copy2(ROOT / "build" / name, out / "build" / name)))

    metadata = {
        "started_utc": now.isoformat(),
        "kind": a.kind,
        "label": a.label,
        "options": a.options,
        "git_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": sys.version,
        "os": platform.platform(),
        "machine": platform.machine(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "memory_bytes": int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        ),
        "driver": DRIVERS[a.kind],
        "checkpoint": a.checkpoint.name,
        "bundle_inventory_sha256": checksum(a.bundle / "sha256.json"),
        "binary_sha256": {p.name: checksum(p) for p in artifacts},
        "source_sha256": {
            str(p.relative_to(ROOT)): checksum(source / p.relative_to(ROOT))
            for p in paths
        },
    }
    write_json(out / "run.json", metadata)
    cmd = [
        sys.executable,
        "-u",
        str(source / "tools" / (DRIVERS[a.kind] + ".py")),
        str(a.checkpoint.resolve()),
        str(a.bundle.resolve()),
        *map(str, artifacts),
        str(out / "results.json"),
        *a.options,
    ]
    with (out / "run.log").open("x", buffering=1) as log:
        try:
            rc = subprocess.run(
                cmd, check=False, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        except KeyboardInterrupt:
            rc = 130
        finally:
            log.flush()
    result = out / "results.json"
    status = "interrupted" if rc == 130 else ("finished" if rc == 0 else "error")
    if (
        a.kind == "gate"
        and result.exists()
        and not json.loads(result.read_bytes())["parity_passed"]
    ):
        status = "parity-failed"
    write_json(
        out / "outcome.json",
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "exit_code": rc,
            "status": status,
            "report_sha256": checksum(result) if result.exists() else None,
        },
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
