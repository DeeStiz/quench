# Optional MSL 4.1 library. Include stages added by later module fragments.
METAL41_AIR = $(patsubst build/%.air,build/metal41/%.air,$(STAGE_AIR))
build/metal41:
	mkdir -p $@

build/metal41/%.air: src/%.metal Makefile mk/metal41.mk | build/metal41
	$(call compile_stage,metal4.1,27.0)

build/metal41/stages.metallib: $$(METAL41_AIR)
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $^

-include $(wildcard build/metal41/*.air.d)

.PHONY: metal41-test
metal41-test: build/stage_device.dylib build/metal41/stages.metallib
metal41-test: TEST_METALLIB = build/metal41/stages.metallib
