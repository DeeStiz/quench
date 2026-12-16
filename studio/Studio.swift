import ImageIO
import SwiftUI
import UniformTypeIdentifiers

struct Photo: Identifiable {
    let id = UUID()
    let data: Data
    let image: NSImage

    init(_ data: Data) throws {
        guard let image = NSImage(data: data) else { throw StudioError("Unreadable image.") }
        self.image = image
        self.data = data
    }

    init(file: URL) throws {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 2048,
        ]
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
            CGImageSourceGetCount(source) == 1,
            let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
            let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]),
            png.count <= 16 << 20
        else { throw StudioError("Choose a still photo smaller than 16 MB after conversion.") }
        try self.init(png)
    }
}

@MainActor @Observable
final class Studio {
    var revisions = Revision.history()
    var selected: Revision?
    var mesh: Mesh?
    var prompt = ""
    var photos: [Photo] = []
    var photoMode = false
    var code = ""
    var savedCode = ""
    var editing = false
    var failure: String?
    var phase = ""
    var task: Task<Void, Never>?
    var online: Bool?
    var busy: Bool { task != nil }
    var dirty: Bool { code != savedCode }
    var canGenerate: Bool {
        !busy && !dirty
            && (photoMode ? !photos.isEmpty : !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    func check() async {
        do {
            _ = try await Dust.catalog()
            online = true
        } catch { online = false }
    }

    func discardOK() -> Bool {
        if busy { return false }
        if !dirty { return true }
        let alert = NSAlert()
        alert.messageText = "Discard source changes?"
        alert.informativeText = "Build a revision to keep your changes."
        alert.addButton(withTitle: "Keep editing")
        alert.addButton(withTitle: "Discard")
        return alert.runModal() == .alertSecondButtonReturn
    }

    func select(_ revision: Revision?) {
        guard discardOK() else { return }
        do {
            let text = try revision.map { try String(contentsOf: $0.source, encoding: .utf8) } ?? ""
            let images =
                try revision.map { rev in
                    try (0..<rev.photos).map { i in
                        try Photo(Data(contentsOf: rev.folder.appendingPathComponent("view-\(i).png")))
                    }
                } ?? []
            selected = revision
            prompt = revision?.prompt ?? ""
            photos = images
            photoMode = !images.isEmpty
            savedCode = text
            code = text
            failure = nil
            mesh = nil
            editing = revision != nil
            if let revision, revision.built {
                mesh = try Mesh(revision.file("stl"))
                editing = false
            }
        } catch { failure = error.localizedDescription }
    }

    func addPhotos() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .heic, .tiff]
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        guard photos.count + panel.urls.count <= 4 else {
            failure = "Choose up to four photos in total."
            return
        }
        do {
            photos += try panel.urls.map(Photo.init(file:))
            failure = nil
        } catch { failure = error.localizedDescription }
    }

    func importProgram() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "py") ?? .plainText]
        guard panel.runModal() == .OK, let file = panel.url, discardOK() else { return }
        do {
            let text = try String(contentsOf: file, encoding: .utf8)
            guard text.utf8.count <= 1_048_576 else { throw StudioError("The program exceeds 1 MiB.") }
            code = savedCode
            select(nil)
            editing = true
            code = text
        } catch { failure = error.localizedDescription }
    }

    func export(_ ext: String) {
        guard let revision = selected else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Quench-\(revision.id.uuidString.prefix(8)).\(ext)"
        if let type = UTType(filenameExtension: ext) { panel.allowedContentTypes = [type] }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let file = ext == "py" ? revision.source : revision.file(ext)
            try Data(contentsOf: file, options: .mappedIfSafe).write(to: url, options: .atomic)
        } catch { failure = error.localizedDescription }
    }

    func start(generate: Bool) {
        guard !busy, generate ? canGenerate : !code.isEmpty else { return }
        let old = selected
        let input = photoMode ? "" : prompt
        let images = photoMode ? photos.map(\.data) : []
        let title =
            generate
            ? (photoMode ? "Photo model" : String(input.trimmingCharacters(in: .whitespacesAndNewlines).prefix(45)))
            : old?.title ?? "Imported model"
        let previousCode = code
        let priorMesh = mesh
        failure = nil
        mesh = nil
        if generate {
            code = ""
            editing = true
        }
        phase = generate ? "Writing Sand3D…" : "Building geometry…"
        task = Task {
            defer {
                phase = ""
                task = nil
            }
            var saved = false
            do {
                if generate {
                    code = try await Dust.generate(prompt: input, images: images) { partial in
                        self.code = partial
                    }
                    online = true
                }
                try Task.checkCancellation()
                let revision = try Revision.save(
                    title: title, prompt: input, images: images,
                    parent: old?.id, code: code)
                selected = revision
                savedCode = code
                revisions.insert(revision, at: 0)
                saved = true
                phase = "Building geometry…"
                mesh = try await Builder.run(revision, resources: Bundle.main.resourceURL!)
                editing = false
            } catch {
                if !saved {
                    mesh = priorMesh
                    if generate && code.isEmpty { code = previousCode }
                }
                editing = true
                if Task.isCancelled {
                    failure = "Stopped. Your previous builds are still available."
                } else if let urlError = error as? URLError {
                    online = false
                    failure = "Check Quench on localhost port 8090. " + urlError.localizedDescription
                } else {
                    failure = error.localizedDescription
                }
            }
        }
    }
}

@MainActor
private final class QuitGuard: NSObject, NSApplicationDelegate {
    weak var studio: Studio?
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let studio else { return .terminateNow }
        if studio.busy {
            let alert = NSAlert()
            alert.messageText = "A model is in progress."
            alert.informativeText = "Stop the job or let it finish before quitting."
            alert.runModal()
            return .terminateCancel
        }
        return studio.discardOK() ? .terminateNow : .terminateCancel
    }
}

@main
struct Quench3D: App {
    @NSApplicationDelegateAdaptor(QuitGuard.self) private var delegate
    @State private var studio = Studio()
    var body: some Scene {
        Window("Quench 3D", id: "main") {
            Workspace(studio: studio)
                .frame(minWidth: 890, minHeight: 610)
                .task {
                    delegate.studio = studio
                    if studio.selected == nil, !studio.dirty { studio.select(studio.revisions.first) }
                    await studio.check()
                }
        }
        .defaultSize(width: 1160, height: 760)
    }
}

private struct Workspace: View {
    @Bindable var studio: Studio
    var body: some View {
        HStack(spacing: 0) {
            Sidebar(studio: studio).frame(width: 306)
            Divider()
            VStack(spacing: 0) {
                if studio.editing {
                    Editor(studio: studio)
                } else if let mesh = studio.mesh, let revision = studio.selected {
                    Inspection(mesh: mesh, revision: revision)
                } else {
                    ContentUnavailableView(
                        "Start a model", systemImage: "cube.transparent",
                        description: Text("Describe one object, add photos or open Sand3D source.")
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                if let error = studio.failure {
                    Divider()
                    HStack {
                        Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange)
                        Text(error).textSelection(.enabled).lineLimit(5)
                        Spacer()
                        Button("Dismiss", systemImage: "xmark") { studio.failure = nil }
                            .labelStyle(.iconOnly).buttonStyle(.plain)
                    }.padding(14).background(.background)
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button("New model", systemImage: "plus") { studio.select(nil) }
                    .keyboardShortcut("n").disabled(studio.busy).help("New model")
            }
            ToolbarItem(placement: .principal) {
                Picker("Workspace", selection: $studio.editing) {
                    Text("Model").tag(false).disabled(studio.mesh == nil)
                    Text("Source").tag(true)
                }.pickerStyle(.segmented).labelsHidden().frame(width: 182).disabled(studio.busy)
            }
            ToolbarItemGroup {
                Button("Show files", systemImage: "folder") {
                    if let folder = studio.selected?.folder { NSWorkspace.shared.open(folder) }
                }.help("Show revision in Finder").disabled(studio.selected == nil)
                Menu {
                    ForEach(["stl", "3mf", "glb"], id: \.self) { ext in
                        Button("Export \(ext.uppercased())…") { studio.export(ext) }.disabled(studio.mesh == nil)
                    }
                    Divider()
                    Button("Save Sand3D source…") { studio.export("py") }
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .disabled(studio.busy || studio.selected == nil || studio.dirty)
            }
        }
    }
}

private struct Sidebar: View {
    @Bindable var studio: Studio
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text("Dust 9B").font(.title2.weight(.semibold))
                Spacer()
                Button {
                    Task { await studio.check() }
                } label: {
                    HStack(spacing: 5) {
                        Circle().fill(studio.online == true ? Color.green : Color.secondary).frame(
                            width: 7, height: 7)
                        Text(studio.online == nil ? "Checking" : studio.online == true ? "Local" : "Offline")
                    }.font(.callout).foregroundStyle(.secondary)
                }.buttonStyle(.plain).help("Check Quench on this Mac").disabled(studio.busy)
            }
            Picker("Input", selection: $studio.photoMode) {
                Text("Description").tag(false)
                Text("Photos").tag(true)
            }.labelsHidden().pickerStyle(.segmented).disabled(studio.busy)
            if studio.photoMode {
                Photos(studio: studio).disabled(studio.busy)
            } else {
                ZStack(alignment: .topLeading) {
                    if studio.prompt.isEmpty {
                        Text("Describe the shape, parts and dimensions in millimetres.")
                            .foregroundStyle(.tertiary).padding(13)
                    }
                    TextEditor(text: $studio.prompt).font(.body).scrollContentBackground(.hidden)
                        .padding(8).disabled(studio.busy)
                }
                .frame(height: 146).background(.background, in: RoundedRectangle(cornerRadius: 9))
                .overlay(RoundedRectangle(cornerRadius: 9).stroke(.quaternary))
            }
            if studio.busy {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(studio.phase)
                    Spacer()
                    Button("Stop") {
                        studio.phase = "Stopping…"
                        studio.task?.cancel()
                    }.disabled(studio.task?.isCancelled == true)
                }.frame(height: 36)
            } else {
                Button {
                    studio.start(generate: true)
                } label: {
                    Label("Generate model", systemImage: "cube").frame(maxWidth: .infinity)
                }.buttonStyle(.borderedProminent).controlSize(.large)
                    .keyboardShortcut(.return, modifiers: [.command])
                    .disabled(!studio.canGenerate)
            }
            Divider()
            HStack {
                Text("Revisions").font(.headline)
                Spacer()
                Button("Import source…") { studio.importProgram() }.buttonStyle(.link)
                    .keyboardShortcut("o").disabled(studio.busy)
            }
            if studio.revisions.isEmpty {
                Text("Each build saves a new revision here.").foregroundStyle(.secondary)
            }
            ScrollView {
                LazyVStack(spacing: 4) {
                    ForEach(studio.revisions) { rev in
                        RevisionRow(revision: rev, selected: studio.selected?.id == rev.id) {
                            studio.select(rev)
                        }.disabled(studio.busy)
                    }
                }
            }
        }.padding(20).background(.bar)
    }
}

private struct RevisionRow: View {
    let revision: Revision
    let selected: Bool
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: revision.built ? "cube" : "doc.text")
                    .foregroundStyle(selected ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 4) {
                    Text(revision.title).fontWeight(.medium).lineLimit(1)
                    Text(revision.date.formatted(date: .abbreviated, time: .standard))
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
            }.padding(10).contentShape(Rectangle())
                .background(Color.accentColor.opacity(selected ? 0.14 : 0), in: RoundedRectangle(cornerRadius: 8))
        }.buttonStyle(.plain)
    }
}

private struct Photos: View {
    let studio: Studio
    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                ForEach(studio.photos) { photo in
                    ZStack(alignment: .topTrailing) {
                        Image(nsImage: photo.image).resizable().scaledToFill().frame(width: 58, height: 68)
                            .clipShape(RoundedRectangle(cornerRadius: 7))
                        Button("Remove", systemImage: "xmark.circle.fill") {
                            studio.photos.removeAll { $0.id == photo.id }
                        }.labelStyle(.iconOnly).buttonStyle(.plain).background(.regularMaterial, in: Circle())
                    }
                }
            }
            Button {
                studio.addPhotos()
            } label: {
                Label("Add photos…", systemImage: "photo.badge.plus").frame(maxWidth: .infinity)
            }.disabled(studio.photos.count >= 4)
            Text("Choose 1–4 views of the same object.").foregroundStyle(.secondary).font(.callout)
        }.frame(height: 146)
    }
}

private struct Editor: View {
    @Bindable var studio: Studio
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Label("Sand3D", systemImage: "chevron.left.forwardslash.chevron.right").font(.headline)
                Text("\(studio.code.utf8.count) bytes").foregroundStyle(.secondary).monospacedDigit()
                Spacer()
                Button("Build revision", systemImage: "hammer") { studio.start(generate: false) }
                    .disabled(studio.code.isEmpty || studio.busy).keyboardShortcut("b")
            }.padding(16)
            Divider()
            SourceEditor(studio: studio).padding(12)
        }.background(.background)
    }
}

// Use a plain text editor so AppKit cannot turn Python quotes into smart quotes.
private struct SourceEditor: NSViewRepresentable {
    @Bindable var studio: Studio

    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        let studio: Studio
        init(_ studio: Studio) { self.studio = studio }
        func textDidChange(_ notification: Notification) {
            if let editor = notification.object as? NSTextView { studio.code = editor.string }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(studio) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let editor = scroll.documentView as! NSTextView
        editor.isRichText = false
        editor.font = .monospacedSystemFont(ofSize: 13, weight: .regular)
        editor.isAutomaticQuoteSubstitutionEnabled = false
        editor.isAutomaticDashSubstitutionEnabled = false
        editor.isAutomaticSpellingCorrectionEnabled = false
        editor.isAutomaticTextReplacementEnabled = false
        editor.allowsUndo = true
        editor.delegate = context.coordinator
        return scroll
    }

    func updateNSView(_ view: NSScrollView, context: Context) {
        let editor = view.documentView as! NSTextView
        editor.isEditable = !studio.busy
        if editor.string != studio.code {
            editor.string = studio.code
            editor.undoManager?.removeAllActions(withTarget: editor)
            if studio.busy { editor.scrollToEndOfDocument(nil) } else { editor.scrollToBeginningOfDocument(nil) }
        }
    }
}

private struct Inspection: View {
    let mesh: Mesh
    let revision: Revision
    @State private var wire = false
    @State private var reset = 0
    @State private var angle: Float = 1.02
    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .topTrailing) {
                Preview(mesh: mesh, viewID: revision.id, reset: reset, wire: wire, angle: angle)
                    .accessibilityLabel("3D model preview")
                HStack {
                    Button("Top", systemImage: "square") {
                        angle = 0
                        reset += 1
                    }.help("View from above")
                    Toggle("Wireframe", systemImage: "cube.transparent", isOn: $wire)
                        .toggleStyle(.button).help("Show triangle edges")
                    Button("Reset", systemImage: "arrow.counterclockwise") {
                        angle = 1.02
                        reset += 1
                    }
                    .help("Reset camera")
                }.labelStyle(.iconOnly).padding(8).background(.regularMaterial, in: Capsule()).padding(16)
            }
            Divider()
            HStack(spacing: 10) {
                Image(systemName: "ruler").foregroundStyle(.secondary)
                Text(String(format: "%.2f × %.2f × %.2f mm", mesh.size.x, mesh.size.y, mesh.size.z))
                    .monospacedDigit().fontWeight(.medium)
                Text("\(mesh.count) triangles").foregroundStyle(.secondary)
                Spacer()
                Text("Drag to orbit · Scroll to zoom").foregroundStyle(.secondary).font(.callout)
            }.padding(.horizontal, 18).frame(height: 46).background(.bar)
        }
    }
}
