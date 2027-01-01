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
delete process.env.QUENCH_STABLE_READS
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
assert.ok(read(ctx).length <= 4000)
assert.match(read(ctx), /Preview ends here/)
assert.match(read(ctx), /261: ## Later topic/)
const after = structuredClone(ctx)
hooks.generate(ctx)
assert.deepEqual(ctx, after)
const quench4 = fixture()
quench4.model.id = "Muse-Glimmer-1.5-30B-Quench4"
hooks.context(quench4)
assert.equal(read(quench4), read(ctx))
for (const prop of [{id:"another"}, {id:"Muse-Glimmer-1.5-30B-oQ4e"}, {providerID:"another"}]) {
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
  assert.equal(c.system.length, 2)
  assert.equal(c.system[1].text, ctx.system[1].text)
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

// Only repeat evidence that is still visible in this prompt. Include a
// changed line, a gap and a second file with the same lines.
const doc = "/repo/docs/setup.md"
const block = (start, end, change) => Array.from({length: end - start + 1},
  (_, i) => (start + i) + ": " + (start + i === change ? "new" : "z".repeat(96))).join("\n")
const range = (path, start, end, change) =>
  "Read file " + path + ", lines " + start + "-" + end + "\n" + block(start, end, change)
const sample = (...pairs) => ({
  system: [], model, messages: pairs.flatMap(([name, path, text], i) => [
    {role:"assistant", content:[{type:"tool-call", id:"a"+i, name, input:{path, limit:100}}]},
    {role:"tool", content:[{type:"tool-result", id:"a"+i, name, result:{type:"text", value:text}}]},
  ]),
})
const result = (ctx, i) => ctx.messages[2*i+1].content[0].result.value
const repeat = sample(["read", doc, range(doc, 1, 30)],
  ["read", doc, range(doc, 8, 42, 18)],
  ["read", doc+"2", range(doc+"2", 1, 30)])
const oldRepeat = structuredClone(repeat)
const storedRepeat = repeat.messages[3].content[0]
hooks.context(repeat)
assert.deepEqual(storedRepeat, oldRepeat.messages[3].content[0])
assert.equal(result(repeat, 0), result(oldRepeat, 0))
assert.equal(result(repeat, 2), result(oldRepeat, 2))
assert.match(result(repeat, 1), /Lines 8-17 are identical/)
assert.match(result(repeat, 1), /18: new\n\[Lines 19-30 are identical/)
assert.ok(result(repeat, 1).endsWith(block(31, 42)))
const twice = structuredClone(repeat)
hooks.generate(repeat)
assert.deepEqual(repeat, twice)
const readPair = (path, text) => ["read", path, text]
const body1 = range(doc, 1, 30)
const body2 = range(doc, 5, 30)
for (const pair of [
  [readPair(doc, "Read file " + doc + ", lines 1-30\n[Earlier read omitted]"), readPair(doc, body2)],
  [readPair(doc, body1), readPair(doc, body2.replace("7: ", "6: "))],
  [readPair(doc, body1), readPair(doc, body2.replace("30: ", "31: "))],
  [readPair(doc, body1), readPair("/other", body2)],
  [readPair(doc, body1), readPair(doc, body2), readPair(doc, "x".repeat(135000))],
  ...["/repo/docs/AGENTS.md", "/repo/docs/SKILL.md", "/repo/src/file.c"].map(path =>
    [readPair(path, range(path, 1, 30)), readPair(path, range(path, 1, 30))]),
]) {
  const ctx = sample(...pair)
  const copy = structuredClone(ctx.messages)
  hooks.generate(ctx)
  assert.deepEqual(ctx.messages, copy)
}

const matches = path => path + ":\n  Line 42: " + "x".repeat(1100)
const grep = (a, b) => "Found 2 matches\n" + matches(a) + "\n\n" + matches(b)
const search = (text) => ["grep", "/repo", text]
const left = "/repo/a", right = "/repo/b"
const data = sample(search(grep(left, right)), search(grep(right, left)),
  search(grep(left, right).replace("42:", "43:")), search(grep(right, left).replace("2 matches", "1 matches")),
  search(grep(right, left) + "\n[Truncated.]"))
const previous = structuredClone(data)
hooks.context(data)
assert.ok(result(data,1).endsWith("/repo/b: 42\n/repo/a: 42"))
for (const i of [0,2,3,4]) assert.equal(result(data,i), result(previous,i))
const storedData = structuredClone(data)
hooks.generate(data)
assert.deepEqual(data, storedData)
const pre = fixture()
const full = read(pre).replace("1-300", "1-5000") + "\n" + "x".repeat(140000)
const bounded = "Read file /repo/docs/runtime.md, lines 1-20\n" +
  body.split("\n").slice(0,20).join("\n")
const repeated = sample(readPair("/repo/docs/runtime.md", full), readPair("/repo/docs/runtime.md", bounded))
delete repeated.messages[0].content[0].input.limit
hooks.context(repeated)
assert.match(result(repeated,0),/Preview ends/)
assert.match(result(repeated,1),/Lines 1-20 are identical/)
// No evidence may come from the previous generation, a mismatched
// call, a different model, or a result no longer retained by OpenCode.
const compact = sample(search(grep(left, right)), search(grep(left, right)),
  readPair(doc, body1), readPair(doc, body2))
const untouched = structuredClone(compact.messages)
const wrongModel = {...structuredClone(compact), model:{...model, id:"other"}}
hooks.generate(wrongModel)
assert.deepEqual(wrongModel.messages, untouched)
const noSource = sample(search(grep(left, right)), readPair(doc, body2))
const retained = structuredClone(noSource.messages)
hooks.generate(noSource)
assert.deepEqual(noSource.messages, retained)
for (const mutation of [
  c => { c.messages[0].content[0].name = "glob" },
  c => { c.messages[0].content[0].id = "different" },
  c => { c.messages[1].content[0].result.type = "error" },
  c => { c.messages[1].content[0].result.value += "\nRead omitted" },
  c => { c.messages[1].content[0].result.value = grep(left, right).replace("xxxx", "yyyy") },
]) {
  const c = sample(search(grep(left, right)), search(grep(left, right)))
  mutation(c)
  const before = structuredClone(c.messages)
  hooks.generate(c)
  assert.deepEqual(c.messages, before)
}
const prev = fixture()
prev.messages.push({role:"assistant",content:[{type:"tool-call", id:"b", name:"read",
  input:{path:"/repo/docs/runtime.md", offset:220, limit:12}}]})
prev.messages.push({role:"tool",content:[{type:"tool-result", id:"b", name:"read",
  result:{type:"text",value:"Read file /repo/docs/runtime.md, lines 220-231\n" +
    body.split("\n").slice(219,231).join("\n")}}]})
const middle = prev.messages[4].content[0].result.value
hooks.context(prev)
hooks.generate(prev)
assert.equal(prev.messages[4].content[0].result.value, middle)
// The preview and its heading index must fit together. Exercise a
// heading that moves out of the introductory excerpt to make room.
const list = fixture()
const many = Array.from({length:300}, (_, i) =>
  (i+1) + ": " + (i === 25 || i >= 100 ? "## " + "y".repeat(148) : "x".repeat(64)))
many[100] = "101: ## " + "u".repeat(121) + "🐠" + "v".repeat(22)
list.messages[2].content[0].result.value = read(list).split("\n")[0] + "\n" + many.join("\n")
hooks.context(list)
assert.ok(read(list).length <= 4000)
assert.ok(read(list).isWellFormed())
const titles = read(list).split("Later headings:\n")[1].split("\n")
assert.equal(titles.length, 24)
assert.match(titles[0], /^26: ## /)
assert.match(titles[1], /^101: ## /)
assert.match(titles.at(-1), /^123: ## /)
const unchanged = structuredClone(list)
hooks.generate(list)
assert.deepEqual(list, unchanged)
const single = fixture()
single.messages[2].content[0].result.value = read(single).split("\n")[0] + "\n1: " + "x".repeat(11000)
const tooLong = read(single)
hooks.context(single)
assert.equal(read(single), tooLong)

// A summary request must start with the same text as the conversation it
// summarizes, or the server reads all of it again. It lacks the newest
// messages, so a limit the conversation passed may not apply to what is left.
const talk = (sessionID, ...extra) => ({sessionID, ...sample(search(grep(left, right)),
  search(grep(right, left)), readPair(doc, body1), readPair(doc, body2), ...extra)})
const start = c => ({system:c.system, messages:c.messages.slice(0, 8)})
const long = readPair(doc, "v".repeat(135000))
for (const [extra, indexed] of [[[], true], [[long], false]]) {
  const chat = talk("a", ...extra), summary = talk("a")
  hooks.context(chat)
  hooks.generate(talk("a"))
  hooks.compaction(summary)
  assert.deepEqual(summary, {...summary, ...start(chat)})
  assert.match(result(summary, 1), /Identical matches/)
  assert.equal(/are identical/.test(result(summary, 3)), indexed)
}
// Only that session is held to it, and only until its next ordinary request.
for (const id of ["b", "a"]) {
  const summary = talk(id)
  hooks.compaction(summary)
  assert.equal(/are identical/.test(result(summary, 3)), id === "b")
  hooks.context(talk(id))
  const later = talk(id)
  hooks.compaction(later)
  assert.match(result(later, 3), /are identical/)
}

// Short results do not push an otherwise safe large-read total over
// the threshold. Long reads still suppress references at the boundary.
const catalog = sample(readPair(doc, body1), readPair(doc, body2),
  readPair(doc, "v".repeat(134999)), readPair(doc, "w".repeat(4095)))
hooks.context(catalog)
assert.match(result(catalog, 1), /identical/)
const crowded = sample(readPair(doc, body1), readPair(doc, body2),
  readPair(doc, "v".repeat(135000-4096)), readPair(doc, "w".repeat(4096)))
const allVisible = structuredClone(crowded.messages)
hooks.context(crowded)
assert.deepEqual(crowded.messages, allVisible)

process.env.QUENCH_STABLE_READS = "1"
const stable = {}
await plugin.setup({session:{hook(name, fn) {stable[name] = fn}}})
const branch = sample(readPair(doc, body1), readPair(doc, body2))
const short = structuredClone(branch)
stable.context(short)
assert.match(result(short, 1), /identical/)
for (const suffix of ["a", "b"]) {
  const fork = sample(readPair(doc, body1), readPair(doc, body2), readPair(doc, suffix.repeat(135000)))
  stable.context(fork)
  assert.deepEqual(fork.messages.slice(0, 4), short.messages)
  const before = structuredClone(fork)
  stable.generate(fork)
  assert.deepEqual(fork, before)
}
const chat = talk("s", long), summary = talk("s")
stable.context(chat)
stable.compaction(summary)
assert.deepEqual(summary, {...summary, ...start(chat)})
assert.match(result(summary, 3), /are identical/)
const atRisk = sample(readPair(doc, range(doc, 1, 60)), readPair(doc, body2))
stable.context(atRisk)
assert.equal(result(atRisk, 1), body2)
const medium = sample(readPair(doc, range(doc, 1, 60)), readPair(doc, body2))
delete medium.messages[0].content[0].input.limit
stable.context(medium)
assert.ok(result(medium, 0).length <= 4000)
assert.match(result(medium, 0), /Preview ends/)
assert.match(result(medium, 1), /identical/)
console.log("Glimmer OpenCode context tests passed")
