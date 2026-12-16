# Qwen4 adapter (PLE tables, shared-page parking, graph builder, decode loop, DFlash2).
ENGINE_SOURCES += src/qwen4_ple.c src/qwen4_park.c src/engine.c src/decode_build.c src/decode_loop.c src/dflash.c src/dflash_check.c src/qwen4_config.c
STAGE_AIR += build/hc_short.air build/stages.air build/delta.air build/sparse.air build/ple.air build/forward_state.air build/mtp.air build/dflash.air
