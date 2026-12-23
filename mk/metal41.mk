# Optional MSL 4.1 library. Include stages added by later module fragments.
METAL41_AIR = $(patsubst build/%.air,build/metal41/%.air,$(STAGE_AIR))
build/metal41:
	mkdir -p $@

build/metal41/%.air: src/%.metal Makefile mk/metal41.mk | build/metal41
	$(call compile_stage,metal4.1,27.0)

build/metal41/stages.metallib: $$(METAL41_AIR)
	$(call link_shaders,27.0) $^

-include $(wildcard build/metal41/*.air.d)

.PHONY: metal41-test
metal41-test: build/stage_device.dylib build/metal41/stages.metallib
metal41-test: TEST_METALLIB = build/metal41/stages.metallib

# Only replace the decoder attention object. Reuse the baseline elsewhere.
build/metal273:
	mkdir -p $@

build/metal273/decoder_attention.air: src/decoder_attention.metal mk/metal41.mk Makefile | build/metal273
	$(call compile_stage,metal4.1,27.3) -DQUENCH_LINEAR_273

build/metal273/stages.metallib: $$(filter-out build/decoder_attention.air,$$(STAGE_AIR)) build/metal273/decoder_attention.air
	$(call link_shaders,27.3) $^

-include build/metal273/decoder_attention.air.d
