// Draws an app icon: swift icon.swift <output.iconset> <webui|comfyui>
import Cocoa

let out = URL(fileURLWithPath: CommandLine.arguments[1])
let comfy = CommandLine.arguments[2] == "comfyui"
try! FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func star(_ cx: CGFloat, _ cy: CGFloat, _ r: CGFloat) -> NSBezierPath {
    let p = NSBezierPath()
    let c = NSPoint(x: cx, y: cy)
    let k = r * 0.16
    p.move(to: NSPoint(x: cx, y: cy + r))
    p.curve(to: NSPoint(x: cx + r, y: cy), controlPoint1: NSPoint(x: c.x + k, y: c.y + k), controlPoint2: NSPoint(x: c.x + k, y: c.y + k))
    p.curve(to: NSPoint(x: cx, y: cy - r), controlPoint1: NSPoint(x: c.x + k, y: c.y - k), controlPoint2: NSPoint(x: c.x + k, y: c.y - k))
    p.curve(to: NSPoint(x: cx - r, y: cy), controlPoint1: NSPoint(x: c.x - k, y: c.y - k), controlPoint2: NSPoint(x: c.x - k, y: c.y - k))
    p.curve(to: NSPoint(x: cx, y: cy + r), controlPoint1: NSPoint(x: c.x - k, y: c.y + k), controlPoint2: NSPoint(x: c.x - k, y: c.y + k))
    p.close()
    return p
}

// Three connected nodes, for the node-graph app.
func drawNodes(in tile: NSBezierPath) {
    NSGradient(colors: [NSColor(red: 0.05, green: 0.07, blue: 0.12, alpha: 1),
                        NSColor(red: 0.10, green: 0.22, blue: 0.36, alpha: 1)])!.draw(in: tile, angle: 70)
    func wire(_ from: NSPoint, _ to: NSPoint, _ color: NSColor) {
        let p = NSBezierPath()
        p.move(to: from)
        p.curve(to: to, controlPoint1: NSPoint(x: from.x + 150, y: from.y), controlPoint2: NSPoint(x: to.x - 150, y: to.y))
        p.lineWidth = 30
        p.lineCapStyle = .round
        color.setStroke()
        p.stroke()
    }
    func node(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ top: NSColor) {
        let r = NSRect(x: x, y: y, width: w, height: h)
        let body = NSBezierPath(roundedRect: r, xRadius: 38, yRadius: 38)
        NSColor(white: 0.93, alpha: 1).setFill()
        body.fill()
        NSGraphicsContext.saveGraphicsState()
        body.addClip()
        top.setFill()
        NSRect(x: x, y: y + h - 72, width: w, height: 72).fill()
        NSGraphicsContext.restoreGraphicsState()
    }
    func dot(_ p: NSPoint, _ color: NSColor) {
        color.setFill()
        NSBezierPath(ovalIn: NSRect(x: p.x - 27, y: p.y - 27, width: 54, height: 54)).fill()
    }
    let yellow = NSColor(red: 0.98, green: 0.78, blue: 0.22, alpha: 1)
    let pink = NSColor(red: 0.93, green: 0.38, blue: 0.62, alpha: 1)
    let teal = NSColor(red: 0.20, green: 0.76, blue: 0.70, alpha: 1)
    wire(NSPoint(x: 435, y: 665), NSPoint(x: 585, y: 520), yellow)
    wire(NSPoint(x: 435, y: 330), NSPoint(x: 585, y: 440), pink)
    node(185, 570, 250, 200, yellow)
    node(185, 235, 250, 200, pink)
    node(585, 355, 255, 270, teal)
    dot(NSPoint(x: 435, y: 665), yellow)
    dot(NSPoint(x: 435, y: 330), pink)
    dot(NSPoint(x: 585, y: 520), yellow)
    dot(NSPoint(x: 585, y: 440), pink)
}

func png(_ px: Int, _ name: String) {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                               colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let s = CGFloat(px) / 1024
    let t = NSAffineTransform()
    t.scale(by: s)
    t.concat()
    // Apple's icon grid: an 824 pt rounded square inside a 1024 pt canvas.
    let tile = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    if comfy {
        drawNodes(in: tile)
    } else {
        NSGradient(colors: [NSColor(red: 0.13, green: 0.07, blue: 0.30, alpha: 1),
                            NSColor(red: 0.48, green: 0.16, blue: 0.62, alpha: 1),
                            NSColor(red: 0.98, green: 0.50, blue: 0.28, alpha: 1)])!.draw(in: tile, angle: 65)
        NSColor.white.setFill()
        star(455, 480, 285).fill()
        star(715, 715, 115).fill()
        star(710, 285, 70).fill()
    }
    NSGraphicsContext.restoreGraphicsState()
    try! rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name))
}

for size in [16, 32, 128, 256, 512] {
    png(size, "icon_\(size)x\(size).png")
    png(size * 2, "icon_\(size)x\(size)@2x.png")
}
