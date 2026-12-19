// build-check: --in tools/opencode-glimmer/server.js
import assert from "node:assert/strict"
import plugin, { reduceContext } from "../tools/opencode-glimmer/server.js"

const model = {providerID: "quench", id: "Muse-Glimmer-1.5-30B-INT4", variant: "xhigh"}
const rules = "<!-- build-agent-rules SHA256 " + "a".repeat(64) + " -->\nkeep this rule\n<!-- /build-agent-rules -->"
const body = Array.from({length: 300}, (_, i) => (i+1) + ": " + (i === 260 ? "## Later topic" : "x".repeat(64))).join("\n")

function fixture(path = "/repo/docs/runtime.md", options = {}) {
  const result = {type:"text", value:"Read file " + path + ", lines 1-300\n" + body}
  return {
    model: {...model},
    system: [{text: [rules, rules, rules.replace("keep", "different")].join("\n")}],
    messages: [
      {role:"user", content:[{type:"text", text:rules}]},
      {role:"assistant", content:[{type:"tool-call", id:"a", name:"read", input:{path, ...options}}]},
      {role:"tool", content:[{type:"tool-result", id:"a", name:"read", result}]},
    ],
  }
}

const hooks = {}
await plugin.setup({session:{hook(name, fn) {hooks[name] = fn}}})
assert.deepEqual(Object.keys(hooks), ["context", "compaction", "generate"])
const ctx = fixture()
const original = structuredClone(ctx)
const read = c => c.messages[2].content[0].result.value
const stored = ctx.messages[2].content[0]
hooks.context(ctx)
assert.equal(stored.result.value, read(original))
assert.equal(ctx.system[0].text.split("keep this rule").length, 2)
assert.match(ctx.system[0].text, /different this rule/)
assert.deepEqual(ctx.model, original.model)
assert.deepEqual(ctx.messages.slice(0,2), original.messages.slice(0,2))
assert.ok(read(ctx).length < 6000)
assert.match(read(ctx), /Preview ends here/)
assert.match(read(ctx), /261: ## Later topic/)
const after = structuredClone(ctx)
hooks.generate(ctx)
assert.deepEqual(ctx, after)
for (const prop of [{id:"another"}, {providerID:"another"}]) {
  const c = fixture()
  Object.assign(c.model, prop)
  const copy = structuredClone(c)
  reduceContext(c)
  assert.deepEqual(c, copy)
}
for (const c of [
  fixture("/repo/docs/AGENTS.md"), fixture("/repo/docs/SKILL.md"), fixture("/repo/docs/CLAUDE.md"),
  fixture("src/main.c"), fixture("README.md", {offset:1}), fixture("README.md", {limit:500}),
]) {
  const before = read(c)
  hooks.compaction(c)
  assert.equal(read(c), before)
  assert.equal(c.system.length, 1)
}
const mismatch = fixture()
mismatch.messages[1].content[0].input.path = "README.md"
hooks.context(mismatch)
assert.equal(read(mismatch), read(original))
for (const changes of [{id:"unknown"}, {name:"shell"}, {result:{type:"error", value:read(original)}}]) {
  const c = fixture()
  Object.assign(c.messages[2].content[0], changes)
  hooks.context(c)
  assert.equal(read(c), read(original))
}
console.log("Glimmer OpenCode context tests passed")
