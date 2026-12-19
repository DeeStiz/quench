// Optional OpenCode v2 session hook. Only changes the outgoing Glimmer context.
const model = "Muse-Glimmer-1.5-30B-INT4"
const guide = "For large documentation, search for relevant headings first and use read with offset and limit. A preview omits lines. Read the needed ranges before relying on them. Reuse evidence already in context."

function uniqueRules(text, seen) {
  return text.replace(/^<!-- build-agent-rules SHA256 [0-9a-f]{64} -->\r?\n[\s\S]*?^<!-- \/build-agent-rules -->\r?$/gm, block => {
    if (seen.has(block)) return "[Identical build rules included above.]"
    seen.add(block)
    return block
  })
}

// Leave bounded reads and instruction files alone. Keep original line numbers
// so the model can request every omitted section. Do not change stored results.
function preview(input, value) {
  if (!input || typeof input.path !== "string" || "limit" in input || "offset" in input ||
      typeof value !== "string" || value.length < 10000 ||
      !/(?:^|\/)(?:README\.md|docs\/[^\n]+\.md)$/i.test(input.path) ||
      /(?:^|\/)(?:AGENTS|CLAUDE|SKILL|GEMINI|CONTRIBUTING)\.md$/i.test(input.path)) return value
  const lines = value.split("\n")
  const header = lines.shift()
  const prefix = "Read file " + input.path + ", lines 1-"
  if (!header.startsWith(prefix) || !/^\d+$/.test(header.slice(prefix.length))) return value
  const kept = []
  const headings = []
  let size = 0
  for (const line of lines) {
    size += line.length + 1
    if (size <= 4608) kept.push(line)
    else if (headings.length < 24 && /^\d+: #{1,4} /.test(line)) headings.push(line.slice(0, 130))
  }
  if (!kept.length) return value
  return [header, ...kept, "[Preview ends here. Use read with offset and limit for omitted lines.]",
          ...(headings.length ? ["Later headings:", ...headings] : [])].join("\n")
}

export function reduceContext(ctx, compacting = false) {
  if (ctx.model?.providerID !== "quench" || ctx.model.id !== model) return
  const seen = new Set()
  for (const part of ctx.system) {
    if (typeof part.text === "string") part.text = uniqueRules(part.text, seen)
  }
  if (!compacting && !ctx.system.some(p => p.text === guide)) ctx.system.push({type:"text", text:guide})
  const calls = new Map()
  for (const message of ctx.messages) {
    if (!Array.isArray(message.content)) continue
    if (message.role === "assistant") {
      for (const part of message.content) {
        if (part.type === "tool-call" && part.name === "read" && part.id) calls.set(part.id, part.input)
      }
    } else if (message.role === "tool") {
      message.content = message.content.map(part => {
        if (part.type !== "tool-result" || part.name !== "read" || part.result?.type !== "text") return part
        const value = preview(calls.get(part.id), part.result.value)
        return value === part.result.value ? part : {...part, result:{...part.result, value}}
      })
    }
  }
}

export default {
  id:"quench-glimmer",
  async setup(api) {
    for (const phase of ["context", "compaction", "generate"])
      await api.session.hook(phase, ctx => reduceContext(ctx, phase === "compaction"))
  },
}
