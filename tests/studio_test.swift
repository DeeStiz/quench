import Foundation
import Synchronization
import simd

// Simulate a request queued on Quench's serialized LLM lane. Its switch runs
// even if a client has already disconnected.
private final class DelayedSwitch: URLProtocol, @unchecked Sendable {
    static let active = Mutex("prior")
    static let restored = Mutex(false)
    static let queued = AsyncStream<Void>.makeStream()
    static let resume = AsyncStream<Void>.makeStream()
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        switch request.url!.path {
        case "/v1/models":
            let current = Self.active.withLock { $0 }
            let entries: [[String: Any]] = ["prior", Dust.id].map { name in
                [
                    "id": name,
                    "quench": ["active": name == current, "lane": "llm", "capabilities": ["image_input"]],
                ]
            }
            respond(try! JSONSerialization.data(withJSONObject: ["data": entries]))
        case "/v1/chat/completions":
            Self.queued.continuation.yield(())
            Task.detached { @Sendable [self] in
                for await _ in Self.resume.stream { break }
                Self.active.withLock { $0 = Dust.id }
                respond(Data("data: [DONE]\n\n".utf8))
            }
        case "/v1/models/load":
            let switched = Self.active.withLock { state in
                let wasDust = state == Dust.id
                state = "prior"
                return wasDust
            }
            Self.restored.withLock { $0 = switched }
            respond(Data())
        default: fatalError("Unexpected request")
        }
    }

    private func respond(_ data: Data) {
        let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
}

@main
struct StudioTests {
    static func checkInput() throws {
        let photo = Data([1, 2, 3])
        for n in 0...4 {
            let request = try Dust.chat(
                prompt: n == 0 ? "  a cup  " : "", images: Array(repeating: photo, count: n))
            precondition(request.url?.absoluteString == "http://127.0.0.1:8090/v1/chat/completions")
            let body = try JSONSerialization.jsonObject(with: request.httpBody!) as! [String: Any]
            precondition(body["model"] as? String == Dust.id && body["stream"] as? Bool == true)
            let content = (body["messages"] as! [[String: Any]])[0]["content"]
            if n == 0 {
                precondition(content as? String == "a cup")
            } else {
                let parts = content as! [[String: String]]
                precondition(
                    parts
                        == Array(
                            repeating: ["type": "image_url", "image_url": "data:image/png;base64,AQID"], count: n))
            }
        }
        for (prompt, n) in [(" ", 0), ("cup", 1), ("", 5)] {
            do {
                _ = try Dust.chat(prompt: prompt, images: Array(repeating: photo, count: n))
                fatalError("Invalid input accepted")
            } catch is StudioError {}
        }
    }

    static func checkCancellation() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [DelayedSwitch.self]
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        let job = Task {
            try await Dust.generate(prompt: "cup", images: [], using: session) { _ in }
        }
        for await _ in DelayedSwitch.queued.stream { break }
        job.cancel()
        try await Task.sleep(for: .milliseconds(100))
        DelayedSwitch.resume.continuation.yield(())
        do {
            _ = try await job.value
            fatalError("Expected cancellation")
        } catch is CancellationError {}
        precondition(DelayedSwitch.restored.withLock { $0 })
        precondition(DelayedSwitch.active.withLock { $0 == "prior" })
    }

    static func main() async throws {
        try await checkCancellation()
        try checkInput()
        defer { try? FileManager.default.removeItem(at: Revision.library) }
        let resources = URL(fileURLWithPath: "build/Quench 3D.app/Contents/Resources", isDirectory: true)
        let code = """
            import sand3d as s3d
            s3d.units("cm")
            def part():
                return s3d.at(s3d.box("size", 1, 2, 3), x=2)
            """
        let first = try Revision.save(title: "Scale", prompt: "", images: [Data([1])], parent: nil, code: code)
        let mesh = try await Builder.run(first, resources: resources)
        precondition(mesh.count == 12 && simd_length(mesh.size - SIMD3(10, 20, 30)) < 0.001)
        let data = try Data(contentsOf: first.file("glb"))
        precondition(data.prefix(4) == Data("glTF".utf8))
        let zip = try Data(contentsOf: first.file("3mf"))
        precondition(zip.prefix(2) == Data("PK".utf8))

        for bad in ["import os", "open('/etc/hosts')", "import sand3d as s3d\ns3d.__dict__", "pass"] {
            let next = try Revision.save(title: "Rejected", prompt: "", images: [], parent: first.id, code: bad)
            do {
                _ = try await Builder.run(next, resources: resources)
                fatalError("Bad program accepted")
            } catch is StudioError {}
            let saved = try String(contentsOf: next.source, encoding: .utf8)
            precondition(saved == bad && !next.built && first.built)
        }
        let history = Revision.history()
        precondition(history.count == 5 && history.first?.parent == first.id && history.last?.photos == 1)
        let raw = try Data(contentsOf: first.file("stl"))
        var invalid = raw
        invalid.replaceSubrange(96..<100, with: [0, 0, 128, 127])
        for broken in [Data(raw.dropLast()), invalid] {
            let url = Revision.library.appendingPathComponent("invalid.stl")
            try broken.write(to: url)
            do {
                _ = try Mesh(url)
                fatalError("Invalid STL accepted")
            } catch is StudioError {}
        }
        print("Quench 3D requests, sandboxed geometry, scale, mesh validation and revision recovery passed")
    }
}
