# Mistral 5 NemoChonk token engine (QD_ARCH_MISTRAL5, docs/nemochonk.md#engine):
# the adapter (src/nemochonk.c) over a converted checkpoint, the Metal-free
# forward graph builder the planner shares (src/nemochonk_graph.c) and the
# converted-checkpoint reader (src/mistral5_config.c). The kernels and their
# emitters come from mk/nemochonk_{residual,gdp,attn,moe}.mk.
ENGINE_SOURCES += src/mistral5_config.c src/nemochonk_graph.c src/nemochonk.c
