"""Launch the measured pinned server, optionally recording a 64K stage trace."""

import argparse
import sys
from pathlib import Path

import mlx.core as mx
from omlx.cli import main as serve
from omlx.custom_kernels import native_kernel_status
from pin_check import verify_wheel
from prefill_hooks import install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--activations", type=Path)
    group.add_argument("--stage-times", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, help="capture all four stages for these layers")
    parser.add_argument("--all-profile-chunks", action="store_true",
                        help="record synchronized stage times for every prefill chunk")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.all_profile_chunks and not options.stage_times:
        parser.error("--all-profile-chunks requires --stage-times")
    if options.args[:2] != ["--", "serve"]:
        parser.error("expected -- serve followed by oMLX server arguments")
    verify_wheel(options.wheel)
    status = native_kernel_status()
    if len(status) != 5 or not all(k["available"] for k in status.values()):
        raise RuntimeError("pinned kernel extensions unavailable")
    mx.set_wired_limit(8 * 2**30)
    if options.activations or options.stage_times:
        install(
            options.activations or options.stage_times,
            timings=bool(options.stage_times),
            layers=options.layers,
            all_chunks=options.all_profile_chunks,
        )
    sys.argv[1:] = options.args[1:]
    serve()


if __name__ == "__main__":
    main()
