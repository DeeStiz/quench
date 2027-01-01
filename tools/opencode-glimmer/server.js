// Optional OpenCode v2 session hook. Only changes the outgoing Glimmer context.
// The two Glimmer files it was tested with. Any other model keeps its full text.
const models = new Set(["Muse-Glimmer-1.5-30B-INT4", "Muse-Glimmer-1.5-30B-Quench4"])
const guide = "For large documentation, search for relevant headings first and use read with offset and limit. A preview omits lines. Read the needed ranges before relying on them. Reuse evidence already in context."

function uniqueRules(text, seen) {
  return text.replace(/^<!-- build-agent-rules SHA256 [0-9a-f]{64} -->\r?\n[\s\S]*?^<!-- \/build-agent-rules -->\r?$/gm, block => {
    if (seen.has(block)) return "[Identical build rules included above.]"
    seen.add(block)
    return block
  })
}

function isDoc(path) {
  return typeof path === "string" &&
    /(?:^|\/)(?:README\.md|docs\/[^\n]+\.md)$/i.test(path) &&
    !/(?:^|\/)(?:AGENTS|CLAUDE|SKILL|GEMINI|CONTRIBUTING)\.md$/i.test(path)
}

// Leave bounded reads and instruction files alone. Keep original line numbers
// so the model can request every omitted section. Do not change stored results.
function preview(input, value, stable) {
  if (!isDoc(input?.path) || "limit" in input || "offset" in input ||
      typeof value !== "string" || value.length < (stable ? 4096 : 10000)) return value
  const lines = value.split("\n")
  const header = lines.shift()
  const prefix = "Read file " + input.path + ", lines 1-"
  if (!header.startsWith(prefix) || !/^\d+$/.test(header.slice(prefix.length))) return value
  // Keep the opening and the heading index together. OpenCode's
  // quench-context hook can discard an older read of 4,096 characters
  // or more. Losing a preview near the start invalidates every later ID.
  const note = "[Preview ends here. Use read with offset and limit for omitted lines.]"
  const title = "Later headings:"
  const heading = line => /^\d+: #{1,4} /.test(line)
  const label = line => line.slice(0, 130).replace(/[\uD800-\uDBFF]$/, "")
  const kept = []
  const headings = []
  let size = header.length + note.length + title.length + 2
  let i = 0
  while (i < lines.length && size + lines[i].length + 1 <= 4000) {
    size += lines[i].length + 1
    kept.push(lines[i++])
  }
  for (; i < lines.length && headings.length < 24; i++) {
    if (!heading(lines[i])) continue
    const text = label(lines[i])
    headings.push(text)
    size += text.length + 1
  }
  while (size > 4000 && kept.length) {
    const line = kept.pop()
    size -= line.length + 1
    if (!heading(line)) continue
    const text = label(line)
    headings.unshift(text)
    size += text.length + 1
    if (headings.length > 24) size -= headings.pop().length + 1
  }
  if (!kept.length) return value
  return [header, ...kept, note, ...(headings.length ? [title, ...headings] : [])].join("\n")
}

// A repeated search can return the same file groups in a different order.
// Compare every displayed line within each file, only in this request. Keep
// the order of the later result and the matching line numbers as an index.
function repeatedSearch(value, seen) {
  if (typeof value !== "string" || value.length < 2048 || value.includes("\r")) return value
  const lines = value.split("\n")
  const header = /^Found ([1-9]\d*) matches$/.exec(lines[0])
  if (!header) return value
  const groups = []
  let count = 0
  for (const line of lines.slice(1)) {
    if (!line) continue
    if (line.startsWith("/") && line.endsWith(":")) {
      groups.push({path:line, text:[line], numbers:[]})
    } else {
      const match = /^  Line ([1-9]\d*): /.exec(line)
      if (!match || !groups.length) return value
      const group = groups.at(-1)
      group.text.push(line)
      group.numbers.push(match[1])
      count++
    }
  }
  if (Number(header[1]) !== count || groups.some(g => !g.numbers.length)) return value
  const key = JSON.stringify(groups.map(g => g.text.join("\n")).sort())
  if (!seen.has(key)) {
    seen.add(key)
    return value
  }
  const index = groups.map(g => g.path + " " + g.numbers.join(", ")).join("\n")
  const short = lines[0] + "\n[Identical matches shown in an earlier grep result above. Lines by file]\n" + index
  return short.length < value.length ? short : value
}

// When an explicit reread overlaps an earlier range, keep the new lines
// and point back to each identical run. The index only lives for this
// outgoing prompt. An omitted read or an unnumbered line adds no evidence.
function repeatedLines(input, value, byPath) {
  const path = input?.path
  if (!isDoc(path) || typeof value !== "string") return value
  const lines = value.split("\n")
  const prefix = "Read file " + path + ", lines "
  if (!lines[0].startsWith(prefix)) return value
  const range = /^([1-9]\d*)-([1-9]\d*)$/.exec(lines[0].slice(prefix.length))
  if (!range) return value
  const start = Number(range[1]), end = Number(range[2])
  if (!Number.isSafeInteger(end) || start > end) return value
  const seen = byPath.get(path) ?? new Map()
  const result = [lines[0]]
  let prev = start - 1, begin = 1, size = 0
  const flush = i => {
    if (size >= 600)
      result.push("[Lines " + (prev - (i - begin) + 1) + "-" + prev + " are identical to the earlier read above.]")
    else
      for (let j = begin; j < i; j++) result.push(lines[j])
    begin = i
    size = 0
  }
  const additions = []
  for (let i = 1; i < lines.length; i++) {
    const match = /^([1-9]\d*): /.exec(lines[i])
    if (!match) {
      flush(i)
      result.push(lines[i])
      begin = i + 1
      continue
    }
    const n = Number(match[1])
    if (n <= prev || n > end) return value
    if (n !== prev + 1) flush(i)
    if (seen.get(n) !== lines[i]) {
      flush(i)
      result.push(lines[i])
      begin = i + 1
      additions.push([n, lines[i]])
    } else size += lines[i].length
    prev = n
  }
  flush(lines.length)
  for (const [n, line] of additions) seen.set(n, line)
  byPath.set(path, seen)
  return result.join("\n")
}

// Sessions whose last ordinary request was too long for the read index below.
// A summary request no longer holds the newest reads and can fall under the
// limit, but it has to start with the same text as the conversation. The
// server reuses a prompt only up to its first difference.
const crowded = new Set()

export function reduceContext(ctx, phase = "context", stable = false) {
  if (ctx.model?.providerID !== "quench" || !models.has(ctx.model.id)) return
  const seen = new Set()
  for (const part of ctx.system) {
    if (typeof part.text === "string") part.text = uniqueRules(part.text, seen)
  }
  if (!ctx.system.some(p => p.text === guide)) ctx.system.push({type:"text", text:guide})
  const calls = new Map()
  const searches = new Set()
  const reads = []
  let chars = 0
  for (const message of ctx.messages) {
    if (!Array.isArray(message.content)) continue
    if (message.role === "assistant") {
      for (const part of message.content) {
        if (part.type === "tool-call" && (part.name === "read" || part.name === "grep") && part.id)
          calls.set(part.id, part)
      }
    } else if (message.role === "tool") {
      message.content = message.content.map((part, index) => {
        if (part.type !== "tool-result" || part.result?.type !== "text" ||
            typeof part.result.value !== "string") return part
        const call = calls.get(part.id)
        const matches = call && part.name === call.name
        let value = part.result.value
        if (part.name === "read") {
          if (matches) {
            value = preview(call.input, value, stable)
            reads.push({message, index, input:call.input})
          }
          // Shorter results do not count toward quench-context's
          // budget for large reads. Count every other read conservatively.
          if (value.length >= 4096) chars += value.length
        } else if (matches && part.name === "grep") {
          value = repeatedSearch(value, searches)
        }
        return value === part.result.value ? part : {...part, result:{...part.result, value}}
      })
    }
  }

  // OpenCode 2.6.3 can send the context output directly. Check the size
  // after previews, before indexing reads. At 135,000 characters the
  // separate quench-context hook may remove the earlier copy.
  const long = !stable && (chars >= 135000 || (phase === "compaction" && crowded.has(ctx.sessionID)))
  if (phase === "context") long ? crowded.add(ctx.sessionID) : crowded.delete(ctx.sessionID)
  if (long) return
  const byPath = new Map()
  for (const {message, index, input} of reads) {
    const part = message.content[index]
    // Only refer to reads the downstream trimmer cannot remove. Later
    // appends can then cross its budget without rewriting earlier notes.
    if (stable && part.result.value.length >= 4096) {
      byPath.delete(input?.path)
      continue
    }
    const value = repeatedLines(input, part.result.value, byPath)
    if (value !== part.result.value)
      message.content[index] = {...part, result:{...part.result, value}}
  }
}

export default {
  id:"quench-glimmer",
  async setup(api) {
    const stable = process.env.QUENCH_STABLE_READS === "1"
    for (const phase of ["context", "compaction", "generate"])
      await api.session.hook(phase, ctx => reduceContext(ctx, phase, stable))
  },
}
