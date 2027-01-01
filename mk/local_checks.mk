# Checks that need this Mac or Node but no model, GPU or running server, so no
# worker runs them with portable-test.

# quench-server over its scripted engine (mk/server_queue.mk), and its lanes.
.PHONY: mac-cpu-test
mac-cpu-test: server-queue-http-test server-security-http-test server-catalog-test server-memory-http-test \
  save-conversations-http-test reasoning-budget-http-test tool-context-http-test reply-form-http-test responses-http-test anthropic-http-test server-embedding-test server-lanes-test \
  server-media-http-test replay-http-test

.PHONY: cloud-setup-test opencode-glimmer-test
cloud-setup-test:
	node tests/cloud_setup_test.cjs
opencode-glimmer-test:
	node tests/opencode_glimmer_test.mjs
