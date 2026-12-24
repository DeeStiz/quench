STAGE_AIR += build/kernel_probe.air
# Only the sources that address opaque 16x32 fragments by lane need a
# second compilation. Link the rest from the exact same objects.
PORTABLE_TILES = $(addprefix build/,$(addsuffix .air,audio_dsp decoder_attention kernel_probe dense_attention dspark gemma4 inkling2 kv_attention latent_attention muse_glimmer nemochonk_moe ple quant_decode qwen35_prefill qwen4_tile sparse staged vocabulary))
TILE_AIR = $(patsubst build/%.air,build/simd/%.air,$(filter $(PORTABLE_TILES),$(STAGE_AIR)))
build/simd:
	mkdir -p $@
build/simd/%.air: src/%.metal Makefile mk/tiles.mk | build/simd
	$(call compile_stage,metal4.0,$(MACOS_MIN)) -DQD_PORTABLE_TILES
build/stages-portable.metallib: $$(filter-out $$(PORTABLE_TILES),$$(STAGE_AIR)) $$(TILE_AIR)
	$(call link_shaders,$(MACOS_MIN)) $^
build/stages.metallib build/metal41/stages.metallib build/metal273/stages.metallib: | build/stages-portable.metallib
-include $(wildcard build/simd/*.air.d)

.PHONY: tile-policy-test
portable-test: tile-policy-test
tile-policy-test: build/tile_policy_test
	build/tile_policy_test
build/tile_policy_test: $(OBJ)/tests/tile_policy_test.o
	$(CC) $(LDFLAGS) $^ -o $@
