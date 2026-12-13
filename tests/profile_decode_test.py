"""Exercise dispatch timestamps with speculative decoding in an exclusive GPU window."""
import argparse
import ctypes as ct
import os
from pathlib import Path

from native_engine_reset_test import Options, Result, u32


def check(lib, model, metallib, draft):
    options = Options(capacity=256, chunk=64, prewarm=1, overlap=1, batch_verify=1,
                      depth=0 if draft else 2, vocab_limit=0 if draft else 32768,
                      dflash_dir=os.fsencode(draft) if draft else None)
    error = ct.create_string_buffer(512)
    engine = lib.qd_engine_open(os.fsencode(model), os.fsencode(metallib),
                                ct.byref(options), error, len(error))
    if not engine:
        raise RuntimeError(error.value.decode())
    prompt = (u32 * 97)(*range(100, 197))
    out = (u32 * 32)()

    def run():
        result = Result()
        if lib.qd_engine_generate(engine, prompt, len(prompt), len(out), out, ct.byref(result)):
            raise RuntimeError(lib.qd_engine_error(engine).decode())
        assert result.mtp[0] and result.mtp[3], "no speculative blocks"
        return list(out), list(result.mtp), result.overlapped

    try:
        baseline = run()
        if lib.stage_profile_dispatches(1):
            raise RuntimeError("dispatch timestamps unavailable")
        traced = run()
        assert lib.stage_stamp_count() >= 2 and not traced[2]
        lib.stage_profile_dispatches(0)
        resumed = run()
        assert baseline[:2] == traced[:2] == resumed[:2]
        assert resumed[2], "encoding did not resume"
        print("DFlash2" if draft else "MTP", "timed and ordinary IDs and draft counts match")
    finally:
        lib.stage_profile_dispatches(0)
        lib.qd_engine_close(engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dflash", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("run in the exclusive GPU window")
    lib = ct.CDLL(str(args.build / "stage_device.dylib"))
    lib.qd_engine_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(Options), ct.c_char_p, ct.c_size_t]
    lib.qd_engine_open.restype = ct.c_void_p
    lib.qd_engine_generate.argtypes = [ct.c_void_p, ct.POINTER(u32), u32, u32,
                                       ct.POINTER(u32), ct.POINTER(Result)]
    lib.qd_engine_error.argtypes = [ct.c_void_p]
    lib.qd_engine_error.restype = ct.c_char_p
    lib.qd_engine_close.argtypes = [ct.c_void_p]
    lib.qd_engine_close.restype = None
    lib.stage_profile_dispatches.argtypes = [u32]
    lib.stage_stamp_count.restype = u32
    check(lib, args.model, args.build / "stages.metallib", args.dflash)


if __name__ == "__main__":
    main()
