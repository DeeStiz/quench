import Foundation
import simd

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct Revision: Identifiable, Codable, Sendable {
    #if STUDIO_TEST
        static let library = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    #else
        static let library = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Dust/Projects", isDirectory: true)
    #endif
    let id: UUID
    let date: Date
    let title: String
    let prompt: String
    let parent: UUID?
    let photos: Int
    var folder: URL { Self.library.appendingPathComponent(id.uuidString, isDirectory: true) }
    var source: URL { folder.appendingPathComponent("source.py") }
    func file(_ ext: String) -> URL { folder.appendingPathComponent("model." + ext) }
    var built: Bool { FileManager.default.fileExists(atPath: file("stl").path) }

    static func history() -> [Revision] {
        let dirs = try? FileManager.default.contentsOfDirectory(at: library, includingPropertiesForKeys: nil)
        return (dirs ?? []).compactMap { dir -> Revision? in
            guard let uuid = UUID(uuidString: dir.lastPathComponent),
                let data = try? Data(contentsOf: dir.appendingPathComponent("revision.json")),
                let revision = try? JSONDecoder().decode(Revision.self, from: data),
                revision.id == uuid, (0...4).contains(revision.photos)
            else { return nil }
            return revision
        }.sorted { $0.date > $1.date }
    }

    static func save(title: String, prompt: String, images: [Data], parent: UUID?, code: String) throws -> Revision
    {
        let rev = Revision(
            id: UUID(), date: Date(), title: title, prompt: prompt, parent: parent, photos: images.count)
        try FileManager.default.createDirectory(
            at: rev.folder, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        try code.write(to: rev.source, atomically: true, encoding: .utf8)
        for (index, image) in images.enumerated() {
            try image.write(to: rev.folder.appendingPathComponent("view-\(index).png"))
        }
        try JSONEncoder().encode(rev).write(
            to: rev.folder.appendingPathComponent("revision.json"), options: .atomic)
        return rev
    }
}

// Prevent a redirect from forwarding user photos to another host.
private final class Loopback: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

enum Dust {
    static let id = "dust-research-v1-9b"
    static let base = URL(string: "http://127.0.0.1:8090/v1/")!
    static let session = URLSession(configuration: .ephemeral, delegate: Loopback(), delegateQueue: nil)
    struct Catalog: Decodable {
        struct Entry: Decodable {
            struct Meta: Decodable {
                let active: Bool
                let lane: String
                let capabilities: [String]
            }
            let id: String
            let quench: Meta
        }
        let data: [Entry]
        var current: String? { data.first { $0.quench.lane == "llm" && $0.quench.active }?.id }
    }

    static func catalog(using session: URLSession = Dust.session) async throws -> Catalog {
        let request = URLRequest(url: base.appendingPathComponent("models"), timeoutInterval: 10)
        let (data, _) = try await session.data(for: request)
        let catalog = try JSONDecoder().decode(Catalog.self, from: data)
        guard catalog.data.contains(where: { $0.id == id && $0.quench.capabilities.contains("image_input") }) else {
            throw StudioError("Register Dust 9B with image support on the local Quench server.")
        }
        return catalog
    }

    static func request(_ endpoint: String, _ body: [String: Any]) throws -> URLRequest {
        var request = URLRequest(url: base.appendingPathComponent(endpoint), timeoutInterval: 900)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    static func chat(prompt: String, images: [Data]) throws -> URLRequest {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard images.count <= 4, images.isEmpty != text.isEmpty else {
            throw StudioError("Enter a description or choose one to four photos.")
        }
        let parts = images.map {
            ["type": "image_url", "image_url": "data:image/png;base64," + $0.base64EncodedString()]
        }
        let content: Any = images.isEmpty ? text as Any : parts as Any
        return try request(
            "chat/completions",
            [
                "model": id, "stream": true, "max_tokens": 15000,
                "temperature": 0, "messages": [["role": "user", "content": content]],
            ])
    }

    static func generate(
        prompt: String, images: [Data], using session: URLSession = Dust.session,
        update: @escaping @MainActor @Sendable (String) -> Void
    ) async throws -> String {
        let query = try chat(prompt: prompt, images: images)
        let previous = try await catalog(using: session).current
        let result: Result<String, Error>
        do {
            result = .success(try await readStream(query, using: session, update: update))
        } catch {
            result = .failure(error)
        }
        // A cancelled generation must not cancel restoration. Leave a newer model selection alone.
        if let previous, previous != id {
            let restored = await Task.detached {
                do {
                    if let current = try await catalog(using: session).current, current != id { return true }
                    let (_, response) = try await session.data(for: request("models/load", ["model": previous]))
                    return (response as? HTTPURLResponse)?.statusCode == 200
                } catch { return false }
            }.value
            if !restored {
                throw StudioError("Could not restore \(previous). Check the local server and the retained source.")
            }
        }
        return try result.get()
    }

    private static func readStream(
        _ request: URLRequest, using session: URLSession,
        update: @escaping @MainActor @Sendable (String) -> Void
    ) async throws -> String {
        try Task.checkCancellation()
        // Quench acquires the LLM lane and switches models before sending headers.
        // A disconnected queued request can still trigger that switch. Wait for
        // headers independently of Stop, then cancel the stream before restoring.
        let (bytes, response) = try await Task.detached {
            try await session.bytes(for: request)
        }.value
        defer { bytes.task.cancel() }
        try Task.checkCancellation()
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            var data = Data()
            for try await byte in bytes.prefix(4096) { data.append(byte) }
            let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            let message = (body?["error"] as? [String: Any])?["message"] as? String
            throw StudioError(message ?? "Quench rejected this request.")
        }
        var code = ""
        var finish = ""
        var done = false
        var last = Date.distantPast
        for try await line in bytes.lines where line.hasPrefix("data: ") {
            try Task.checkCancellation()
            if line == "data: [DONE]" {
                done = true
                break
            }
            guard let json = try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any],
                json["model"] as? String == id,
                let choice = (json["choices"] as? [[String: Any]])?.first
            else {
                throw StudioError("Unexpected Quench response.")
            }
            if let delta = choice["delta"] as? [String: Any], let text = delta["content"] as? String {
                code += text
                if Date().timeIntervalSince(last) > 0.15 {
                    await update(code)
                    last = Date()
                }
            }
            if let reason = choice["finish_reason"] as? String { finish = reason }
        }
        await update(code)
        guard done, finish == "stop", !code.isEmpty else {
            throw StudioError("Dust stopped before finishing the program. Edit the draft or try a simpler input.")
        }
        return code
    }
}

// Binary STL is the preview source, so dimensions and viewer geometry match the print export.
struct Mesh: Sendable {
    let data: Data
    let count: Int
    let center: SIMD3<Float>
    let size: SIMD3<Float>

    init(_ url: URL) throws {
        let raw = try Data(contentsOf: url, options: .mappedIfSafe)
        guard raw.count >= 84 else { throw StudioError("Empty mesh.") }
        let triangles = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 80, as: UInt32.self) })
        guard triangles > 0, triangles <= 2_000_000, raw.count == 84 + triangles * 50 else {
            throw StudioError("Invalid mesh size.")
        }
        var lo = SIMD3<Float>(repeating: .infinity)
        var hi = -lo
        try raw.withUnsafeBytes { bytes in
            for base in stride(from: 84, to: raw.count, by: 50) {
                for i in 3..<12 {
                    let x = bytes.loadUnaligned(fromByteOffset: base + 4 * i, as: Float.self)
                    guard x.isFinite else { throw StudioError("Invalid coordinate.") }
                    lo[i % 3] = min(lo[i % 3], x)
                    hi[i % 3] = max(hi[i % 3], x)
                }
            }
        }
        data = raw
        count = triangles
        center = (hi + lo) / 2
        size = hi - lo
        guard simd_length(size).isFinite, simd_length(size) > 0 else { throw StudioError("Degenerate mesh.") }
    }
}

enum Builder {
    static let blender = "/Applications/Blender.app/Contents/MacOS/Blender"
    static func run(_ revision: Revision, resources: URL) async throws -> Mesh {
        let fm = FileManager.default
        guard fm.isExecutableFile(atPath: blender) else {
            throw StudioError("Install Blender 5.3.1 or newer in Applications.")
        }
        // Seatbelt matches kernel paths. Foundation may shorten /private/var to /var.
        guard let path = realpath(fm.temporaryDirectory.path, nil) else {
            throw StudioError("Cannot resolve the temporary directory.")
        }
        defer { free(path) }
        let dir = URL(fileURLWithPath: String(cString: path), isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: dir) }
        let input = try Data(contentsOf: revision.source)
        guard input.count <= 1_048_576 else { throw StudioError("The program exceeds 1 MiB.") }
        try input.write(to: dir.appendingPathComponent("source.py"))
        let log = revision.folder.appendingPathComponent("build.log")
        try Data().write(to: log)
        let output = try FileHandle(forWritingTo: log)
        defer { try? output.close() }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
        proc.currentDirectoryURL = dir
        proc.environment = [
            "PATH": "/usr/bin:/bin", "HOME": dir.path, "TMPDIR": dir.path,
            "LANG": "en_US.UTF-8", "BLENDER_USER_RESOURCES": dir.path + "/user",
        ]
        proc.arguments = [
            "-D", "APP=" + resources.path, "-D", "JOB=" + dir.path, "-f",
            resources.path + "/blender.sb", blender, "-b", "--factory-startup", "-t", "2",
            "--disable-autoexec", "--python-exit-code", "1",
            "--python", resources.path + "/geometry.py", "--", dir.path,
        ]
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = output
        proc.standardError = output
        try Task.checkCancellation()
        try proc.run()
        let deadline = ContinuousClock.now + .seconds(180)
        do {
            while proc.isRunning {
                try await Task.sleep(for: .milliseconds(100))
                if ContinuousClock.now > deadline { throw StudioError("Blender exceeded three minutes.") }
            }
        } catch {
            if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
            proc.waitUntilExit()
            throw error
        }
        guard proc.terminationReason == .exit, proc.terminationStatus == 0 else {
            let lines = (try? String(contentsOf: log, encoding: .utf8))?.split(separator: "\n")
            let detail =
                lines?.last(where: { $0.contains("Error:") && !$0.hasPrefix("Error: script failed") })
                ?? lines?.last
            throw StudioError(String((detail ?? "Blender failed. See build.log.").prefix(350)))
        }
        let stl = dir.appendingPathComponent("model.stl")
        for ext in ["3mf", "glb", "stl"] {
            let item = dir.appendingPathComponent("model." + ext)
            let attrs = try fm.attributesOfItem(atPath: item.path)
            guard attrs[.type] as? FileAttributeType == .typeRegular, (attrs[.size] as? Int ?? 0) > 0 else {
                throw StudioError("Missing or invalid \(ext) export.")
            }
        }
        let mesh = try Mesh(stl)
        try Task.checkCancellation()
        for ext in ["3mf", "glb", "stl"] {
            try fm.copyItem(at: dir.appendingPathComponent("model." + ext), to: revision.file(ext))
        }
        return mesh
    }
}
