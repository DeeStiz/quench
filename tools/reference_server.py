"""Launch the measured pinned server, optionally recording a 64K stage trace."""

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

import mlx.core as mx
from omlx.cli import main as serve
from omlx.custom_kernels import native_kernel_status
from pin_check import verify_wheel
from prefill_hooks import install


def configure_step(rows, schedule):
    """Override only the isolated benchmark scheduler before cache alignment."""
    from omlx.scheduler import Scheduler, SchedulerConfig

    initialize = Scheduler.__init__

    def initialize_with_step(self, model, tokenizer, config=None, stream=None):
        configured = replace(config or SchedulerConfig(), prefill_step_size=rows)
        before_alignment = configured.prefill_step_size
        initialize(self, model, tokenizer, configured, stream)
        if schedule is not None:
            with schedule.with_suffix(".scheduler.jsonl").open("a") as output:
                print(json.dumps({"configured_before_alignment": before_alignment,
                                  "initialized": self.config.prefill_step_size}), file=output)

    Scheduler.__init__ = initialize_with_step


def record_schedule(path):
    """Read host-visible shapes without evaluating arrays or waiting on the GPU."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpModel

    original = Qwen4ExpModel.__call__
    rows = []
    total = 0
    start_marker = path.with_suffix(".start")

    def observe(model, inputs, *args, **kwargs):
        nonlocal total
        count = inputs.shape[1]
        if total < 65536 and (total or start_marker.exists()):
            rows.append(count)
            total += count
            if total == 65536:
                path.write_text(json.dumps(rows) + "\n")
        return original(model, inputs, *args, **kwargs)

    Qwen4ExpModel.__call__ = observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--activations", type=Path)
    group.add_argument("--stage-times", type=Path)
    parser.add_argument("--prefill-step", type=int, choices=(2048, 4096))
    parser.add_argument("--chunk-schedule", type=Path,
                        help="record host row counts after the sibling .start marker appears")
    parser.add_argument("--command-times", nargs=2, metavar=("DYLIB", "CSV"), type=Path)
    parser.add_argument("--ple-times", type=Path, help="record asynchronous host PLE intervals")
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
    if options.command_times:
        import ctypes
        library, output = options.command_times
        observer = ctypes.CDLL(str(library.resolve()))
        if observer.startCommandTimes(bytes(output)) != 0:
            raise RuntimeError("unable to initialize command buffer timing")
    if options.prefill_step:
        configure_step(options.prefill_step, options.chunk_schedule)
    if options.chunk_schedule:
        record_schedule(options.chunk_schedule)
    if options.ple_times:
        from request_timeline import record_ple
        record_ple(options.ple_times)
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
