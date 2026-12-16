import MetalKit
import SwiftUI
import simd

struct Preview: NSViewRepresentable {
    let mesh: Mesh
    let viewID: UUID
    let reset: Int
    let wire: Bool
    let angle: Float

    func makeNSView(context: Context) -> Viewport { Viewport() }

    func updateNSView(_ view: Viewport, context: Context) {
        if view.modelID != viewID {
            view.modelID = viewID
            view.setMesh(mesh)
            view.reset(angle)
        }
        if view.serial != reset {
            view.serial = reset
            view.reset(angle)
        }
        view.wire = wire
        view.needsDisplay = true
    }
}

@MainActor
final class Viewport: MTKView {
    private var queue: MTLCommandQueue?
    private var solid, background: MTLRenderPipelineState?
    private var depth: MTLDepthStencilState?
    private var buffer: MTLBuffer?
    private var count = 0
    private var center = SIMD4<Float>()
    private var height: Float = 0
    private var footprint: Float = 0
    private var yaw: Float = 1, tilt: Float = 0.38, zoom: Float = 1
    private var pan = SIMD2<Float>()
    var wire = false
    var serial = 0
    var modelID: UUID?

    init() {
        super.init(frame: .zero, device: MTLCreateSystemDefaultDevice())
        isPaused = true
        enableSetNeedsDisplay = true
        colorPixelFormat = .bgra8Unorm_srgb
        depthStencilPixelFormat = .depth32Float
        sampleCount = device?.supportsTextureSampleCount(4) == true ? 4 : 1
        do {
            guard let device, let shader = Bundle.main.url(forResource: "Preview", withExtension: "metal") else {
                throw StudioError("Metal preview unavailable.")
            }
            queue = device.makeCommandQueue()
            let library = try device.makeLibrary(source: String(contentsOf: shader, encoding: .utf8), options: nil)
            func pipeline(_ vertex: String, _ fragment: String) throws -> MTLRenderPipelineState {
                let cfg = MTLRenderPipelineDescriptor()
                cfg.vertexFunction = library.makeFunction(name: vertex)
                cfg.fragmentFunction = library.makeFunction(name: fragment)
                cfg.colorAttachments[0].pixelFormat = colorPixelFormat
                cfg.depthAttachmentPixelFormat = depthStencilPixelFormat
                cfg.rasterSampleCount = sampleCount
                return try device.makeRenderPipelineState(descriptor: cfg)
            }
            solid = try pipeline("surface", "porcelain")
            background = try pipeline("canvas", "backdrop")
            let test = MTLDepthStencilDescriptor()
            test.depthCompareFunction = .less
            test.isDepthWriteEnabled = true
            depth = device.makeDepthStencilState(descriptor: test)
        } catch {
            let text = NSTextField(wrappingLabelWithString: error.localizedDescription)
            text.frame = CGRect(x: 16, y: 60, width: 400, height: 200)
            addSubview(text)
        }
    }

    required init(coder: NSCoder) { fatalError() }

    func setMesh(_ mesh: Mesh) {
        buffer = mesh.data.withUnsafeBytes { raw in
            device?.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
        }
        count = mesh.count * 3
        let factor = 2 / simd_length(mesh.size)
        center = SIMD4(mesh.center, factor)
        height = mesh.size.z * factor / 2
        footprint = max(mesh.size.x, mesh.size.y) * factor / 2
    }

    func reset(_ angle: Float) {
        yaw = angle
        tilt = angle == 0 ? .pi / 2 : 0.38
        pan = .zero
        zoom = 1
        needsDisplay = true
    }

    private var lastPoint = NSPoint.zero

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func mouseDown(with event: NSEvent) {
        lastPoint = event.locationInWindow
        if event.clickCount == 2 { reset(1.02) }
    }

    override func mouseDragged(with event: NSEvent) {
        let p = event.locationInWindow
        let dx = p.x - lastPoint.x
        let dy = lastPoint.y - p.y
        lastPoint = p
        if event.modifierFlags.contains(.shift) {
            pan += SIMD2(
                2 * Float(dx / max(1, bounds.width)),
                -2 * Float(dy / max(1, bounds.height)))
        } else {
            yaw -= Float(dx) * 0.009
            tilt = min(.pi / 2, max(-.pi / 2, tilt + Float(dy) * 0.009))
        }
        needsDisplay = true
    }

    override func scrollWheel(with event: NSEvent) {
        scale(exp(Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.009 : 0.09)))
    }

    override func magnify(with event: NSEvent) { scale(1 + Float(event.magnification)) }

    private func scale(_ by: Float) {
        zoom = min(14, max(0.2, zoom * by))
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let solid, let background, let buffer, let queue,
            let drawable = currentDrawable, let pass = currentRenderPassDescriptor,
            let command = queue.makeCommandBuffer(),
            let encoder = command.makeRenderCommandEncoder(descriptor: pass)
        else { return }
        let eye = SIMD3(cos(yaw) * cos(tilt), sin(yaw) * cos(tilt), sin(tilt))
        let right = SIMD3(-sin(yaw), cos(yaw), 0)
        let w = Float(drawableSize.width)
        let h = Float(drawableSize.height)
        let k = min(w, h) * 0.82 * zoom
        let uniforms: [SIMD4<Float>] = [
            center, SIMD4(right, 0), SIMD4(cross(eye, right), 0), SIMD4(eye, 0),
            SIMD4(k / w, k / h, height, 0), SIMD4(pan.x, pan.y, wire ? 1 : 0, footprint),
        ]
        uniforms.withUnsafeBytes {
            encoder.setVertexBytes($0.baseAddress!, length: $0.count, index: 1)
            encoder.setFragmentBytes($0.baseAddress!, length: $0.count, index: 1)
        }
        encoder.setRenderPipelineState(background)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.setRenderPipelineState(solid)
        encoder.setDepthStencilState(depth)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.setTriangleFillMode(wire ? .lines : .fill)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: count)
        encoder.endEncoding()
        command.present(drawable)
        command.commit()
    }
}
