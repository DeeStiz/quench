STAGE_AIR += build/kernel_probe.air
# Only the sources that address opaque 16x32 fragments by lane need a
# separate compilation. Link the rest from the exact same objects.
PORTABLE_TILES = $(addprefix build/,$(addsuffix .air,audio_dsp decoder_attention exl3 kernel_probe dense_attention dspark gemma4 inkling2 kv_attention latent_attention muse_glimmer nemochonk_attn nemochonk_moe ple q4x_ops quant_decode layer_prefill qwen4_tile sparse staged vocabulary))
TILE_AIR = $(patsubst build/%.air,build/simd/%.air,$(filter $(PORTABLE_TILES),$(STAGE_AIR)))
MMA_AIR = $(patsubst build/simd/%,build/mma/%,$(TILE_AIR))
LINEAR_AIR = $(patsubst build/simd/%,build/linear/%,$(TILE_AIR))
build/mma:
	mkdir -p $@
build/mma/%.air: src/%.metal Makefile mk/tiles.mk | build/mma
	$(call compile_stage,metal4.0,$(MACOS_MIN)) -DQD_PORTABLE_TILES -DQD_MMA_TILES
build/stages-mma.metallib: $$(filter-out $$(PORTABLE_TILES),$$(STAGE_AIR)) $$(MMA_AIR)
	$(call link_shaders,$(MACOS_MIN)) $^
-include $(wildcard build/mma/*.air.d)
build/linear:
	mkdir -p $@
build/linear/%.air: src/%.metal Makefile mk/tiles.mk | build/linear
	$(call compile_stage,metal4.0,$(MACOS_MIN)) -DQD_LINEAR_TILES -DQD_PORTABLE_TILES -DQD_MMA_TILES
build/stages-linear.metallib: $$(filter-out $$(PORTABLE_TILES),$$(STAGE_AIR)) $$(LINEAR_AIR)
	$(call link_shaders,$(MACOS_MIN)) $^
-include $(wildcard build/linear/*.air.d)
build/simd:
	mkdir -p $@
build/simd/%.air: src/%.metal Makefile mk/tiles.mk | build/simd
	$(call compile_stage,metal4.0,$(MACOS_MIN)) -DQD_PORTABLE_TILES
build/stages-portable.metallib: $$(filter-out $$(PORTABLE_TILES),$$(STAGE_AIR)) $$(TILE_AIR)
	$(call link_shaders,$(MACOS_MIN)) $^
build/stages.metallib build/metal41/stages.metallib build/metal273/stages.metallib: | build/stages-portable.metallib build/stages-mma.metallib build/stages-linear.metallib
-include $(wildcard build/simd/*.air.d)

.PHONY: hardware-matrix-test
portable-test: hardware-matrix-test
hardware-matrix-test:
	$(PYTHON) tools/hardware_matrix.py --check
	$(PYTHON) tests/hardware_matrix_test.py

.PHONY: tile-policy-test
portable-test: tile-policy-test
tile-policy-test: build/tile_policy_test
	build/tile_policy_test
build/tile_policy_test: $(OBJ)/tests/tile_policy_test.o
	$(CC) $(LDFLAGS) $^ -o $@
