// A small Mac window around a local image-generation web server: "Stable Diffusion.app" (AUTOMATIC1111 WebUI)
// and "ComfyUI.app" are both built from this file; the AppKind key in Info.plist says which one it is.
// Opening the app runs the server's run.sh and shows the UI; quitting stops the server.
// If a server is already running (started from Terminal) the app only connects to it and leaves it running.
import Cocoa
import WebKit
import UniformTypeIdentifiers

struct Config {
    let name: String            // app name, window title and menus
    let folder: String          // install folder inside the home folder; holds run.sh
    let port: Int
    let pageMarker: String      // text that identifies this server's front page
    let logName: String
    let outputs: String
    let models: String
    let outputsShortcutNeedsShift: Bool   // ComfyUI uses ⌘O itself (open workflow)
    let busyTitle: String
    let busyText: String
}

let isComfy = Bundle.main.object(forInfoDictionaryKey: "AppKind") as? String == "comfyui"
let config = isComfy
    ? Config(name: "ComfyUI", folder: "ComfyUI", port: 8188, pageMarker: "ComfyUI",
             logName: "ComfyUI.log", outputs: "output", models: "models", outputsShortcutNeedsShift: true,
             busyTitle: "A workflow is still running",
             busyText: "Quitting stops the server. The run and anything queued are lost.")
    : Config(name: "Stable Diffusion", folder: "stable-diffusion-webui", port: 7860, pageMarker: "Stable Diffusion",
             logName: "Stable Diffusion WebUI.log", outputs: "outputs", models: "models/Stable-diffusion",
             outputsShortcutNeedsShift: false,
             busyTitle: "An image is still generating",
             busyText: "Quitting stops the server and that image is lost.")

let home = FileManager.default.homeDirectoryForCurrentUser
let serverDir = home.appendingPathComponent(config.folder)
let logURL = home.appendingPathComponent("Library/Logs/" + config.logName)
let defaultURL = URL(string: "http://127.0.0.1:\(config.port)/")!

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate,
                         WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var cover: NSView!
    var spinner = NSProgressIndicator()
    var titleLabel = NSTextField(labelWithString: "")
    var statusLabel = NSTextField(labelWithString: "")
    var logScroll: NSScrollView!
    var logText: NSTextView!
    var logButton: NSButton!
    var retryButton: NSButton!

    var server: Process?
    var serverURL = defaultURL
    var startupSeen = false
    var pageLoaded = false
    var stopping = false
    var loadRetries = 0
    var logFile: FileHandle?
    var tail: [String] = []
    var partial = ""
    var activity: NSObjectProtocol?

    // MARK: - Launch

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenus()
        buildWindow()
        NSApp.activate(ignoringOtherApps: true)
        connectOrStart()
    }

    func connectOrStart() {
        showCover("Starting \(config.name)…", "Looking for a running server")
        probe(defaultURL) { running in
            if running {
                self.serverURL = defaultURL
                self.loadUI()
            } else {
                self.startServer()
            }
        }
    }

    /// True when this app's server answers at `url`.
    func probe(_ url: URL, _ done: @escaping (Bool) -> Void) {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 3)
        req.httpMethod = "GET"
        URLSession.shared.dataTask(with: req) { data, _, _ in
            let ok = data.map { String(decoding: $0, as: UTF8.self).contains(config.pageMarker) } ?? false
            DispatchQueue.main.async { done(ok) }
        }.resume()
    }

    // MARK: - Server

    func startServer() {
        let script = serverDir.appendingPathComponent("run.sh").path
        guard FileManager.default.isExecutableFile(atPath: script) else {
            showError("\(config.name) is not installed",
                      "Nothing to run at \(script)")
            return
        }
        startupSeen = false
        pageLoaded = false
        stopping = false
        tail = []
        partial = ""
        logText.string = ""
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        logFile = try? FileHandle(forWritingTo: logURL)
        statusLabel.stringValue = "Starting the server"

        // The small background loop stops the server if the app disappears (crash, Force Quit).
        // `exec` keeps the same process id, so `server` below is Python itself.
        let wrapper = """
        me=$$
        ( while kill -0 "$1" 2>/dev/null && kill -0 $me 2>/dev/null; do sleep 2; done
          kill -0 "$1" 2>/dev/null || kill $me 2>/dev/null ) >/dev/null 2>&1 &
        exec "$0"
        """
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = ["-c", wrapper, script, String(ProcessInfo.processInfo.processIdentifier)]
        p.currentDirectoryURL = serverDir
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/usr/local/bin:/opt/homebrew/bin:" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
        env["LANG"] = env["LANG"] ?? "en_US.UTF-8"
        env["PYTHONUNBUFFERED"] = "1"      // so the startup lines arrive as they are printed
        env["SD_WEBUI_RESTARTING"] = "1"   // stops the web UI from also opening the default browser
        p.environment = env

        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async {
                guard let self = self, self.server === p else { return }
                self.consume(data)
            }
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async { self?.serverEnded(proc) }
        }
        do {
            try p.run()
        } catch {
            showError("Could not start the server", error.localizedDescription)
            return
        }
        server = p
        // Keep macOS from napping the app (and slowing its child) while a long image is generating.
        if activity == nil {
            activity = ProcessInfo.processInfo.beginActivity(
                options: .userInitiatedAllowingIdleSystemSleep, reason: "\(config.name) server")
        }
    }

    func consume(_ data: Data) {
        logFile?.write(data)
        partial += String(decoding: data, as: UTF8.self)
        var pieces = partial.components(separatedBy: CharacterSet(charactersIn: "\r\n"))
        partial = pieces.removeLast()
        for line in pieces where !line.trimmingCharacters(in: .whitespaces).isEmpty {
            handle(line)
        }
    }

    func handle(_ line: String) {
        tail.append(line)
        if tail.count > 400 { tail.removeFirst(tail.count - 400) }
        if !cover.isHidden {
            statusLabel.stringValue = line
            if !logScroll.isHidden { refreshLog() }
        }
        if isComfy {
            // "To see the GUI go to: http://127.0.0.1:8188" is printed once the server is listening.
            if let url = address(in: line, after: "To see the GUI go to:") {
                serverURL = url
                finishStartup()
            }
        } else {
            if let url = address(in: line, after: "Running on local URL:") {
                serverURL = url
                // Fallback in case the "Startup time" line never comes.
                DispatchQueue.main.asyncAfter(deadline: .now() + 20) { self.finishStartup() }
            }
            if line.hasPrefix("Startup time:") { finishStartup() }
        }
    }

    func address(in line: String, after marker: String) -> URL? {
        guard let r = line.range(of: marker) else { return nil }
        return URL(string: line[r.upperBound...].trimmingCharacters(in: .whitespaces))
    }

    func finishStartup() {
        guard !startupSeen, server?.isRunning == true else { return }
        startupSeen = true
        loadUI()
    }

    func serverEnded(_ proc: Process) {
        guard server === proc else { return }
        server = nil
        if stopping { return }
        showError("The server stopped",
                  "It ended with code \(proc.terminationStatus). The log below says why.")
        refreshLog()
        logScroll.isHidden = false
        logButton.title = "Hide Log"
    }

    /// Ctrl-C first (the web UI handles it), force after a few seconds.
    func stopServer(_ done: @escaping () -> Void) {
        guard let p = server, p.isRunning else { server = nil; done(); return }
        stopping = true
        p.interrupt()
        DispatchQueue.global().async {
            for _ in 0..<50 where p.isRunning { usleep(100_000) }
            if p.isRunning { kill(p.processIdentifier, SIGKILL) }
            p.waitUntilExit()
            DispatchQueue.main.async { self.server = nil; done() }
        }
    }

    // MARK: - Window

    func buildWindow() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 900),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = config.name
        window.delegate = self
        window.minSize = NSSize(width: 700, height: 500)
        window.collectionBehavior = [.fullScreenPrimary]
        window.center()
        window.setFrameAutosaveName("main")

        let content = NSView(frame: window.contentLayoutRect)
        window.contentView = content

        let config = WKWebViewConfiguration()
        web = WKWebView(frame: content.bounds, configuration: config)
        web.autoresizingMask = [.width, .height]
        web.navigationDelegate = self
        web.uiDelegate = self
        content.addSubview(web)

        cover = NSBox(frame: content.bounds)
        let box = cover as! NSBox
        box.boxType = .custom
        box.borderWidth = 0
        box.fillColor = .windowBackgroundColor
        box.contentViewMargins = .zero
        box.autoresizingMask = [.width, .height]
        content.addSubview(box)

        spinner.style = .spinning
        titleLabel.font = .systemFont(ofSize: 20, weight: .semibold)
        statusLabel.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.alignment = .center
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        logButton = NSButton(title: "Show Log", target: self, action: #selector(toggleLog))
        retryButton = NSButton(title: "Try Again", target: self, action: #selector(restartServer))
        let buttons = NSStackView(views: [logButton, retryButton])
        buttons.setHuggingPriority(.defaultHigh, for: .horizontal)   // keeps the buttons centred

        logScroll = NSTextView.scrollableTextView()
        logText = (logScroll.documentView as! NSTextView)
        logText.isEditable = false
        logText.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        logScroll.isHidden = true

        let stack = NSStackView(views: [spinner, titleLabel, statusLabel, buttons, logScroll])
        stack.orientation = .vertical
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        let host = box.contentView!
        host.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.centerXAnchor.constraint(equalTo: host.centerXAnchor),
            stack.centerYAnchor.constraint(equalTo: host.centerYAnchor),
            stack.widthAnchor.constraint(equalTo: host.widthAnchor, multiplier: 0.75),
            statusLabel.widthAnchor.constraint(equalTo: stack.widthAnchor),
            logScroll.widthAnchor.constraint(equalTo: stack.widthAnchor),
            logScroll.heightAnchor.constraint(equalTo: host.heightAnchor, multiplier: 0.5),
        ])
        window.makeKeyAndOrderFront(nil)
    }

    func showCover(_ title: String, _ status: String) {
        titleLabel.stringValue = title
        statusLabel.stringValue = status
        spinner.isHidden = false
        spinner.startAnimation(nil)
        retryButton.isHidden = true
        cover.isHidden = false
    }

    func showError(_ title: String, _ status: String) {
        showCover(title, status)
        spinner.stopAnimation(nil)
        spinner.isHidden = true
        retryButton.isHidden = false
    }

    func refreshLog() {
        logText.string = tail.joined(separator: "\n")
        logText.scrollToEndOfDocument(nil)
    }

    @objc func toggleLog() {
        logScroll.isHidden.toggle()
        logButton.title = logScroll.isHidden ? "Show Log" : "Hide Log"
        if !logScroll.isHidden { refreshLog() }
    }

    func loadUI() {
        statusLabel.stringValue = "Opening the interface"
        web.load(URLRequest(url: serverURL, cachePolicy: .reloadIgnoringLocalCacheData))
    }

    // Closing the window quits, which stops the server and frees the GPU memory.
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        NSApp.terminate(nil)
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard server?.isRunning == true else { return .terminateNow }
        let quit = {
            self.showCover("Stopping the server…", "")
            self.logButton.isHidden = true
            self.stopServer { NSApp.reply(toApplicationShouldTerminate: true) }
        }
        guard pageLoaded else {
            DispatchQueue.main.async { quit() }
            return .terminateLater
        }
        checkBusy { busy in
            guard busy else { quit(); return }
            let a = NSAlert()
            a.messageText = config.busyTitle
            a.informativeText = config.busyText
            a.addButton(withTitle: "Keep Generating")
            a.addButton(withTitle: "Quit")
            self.window.deminiaturize(nil)
            NSApp.activate(ignoringOtherApps: true)
            a.beginSheetModal(for: self.window) { r in
                if r == .alertFirstButtonReturn {
                    NSApp.reply(toApplicationShouldTerminate: false)
                } else {
                    quit()
                }
            }
        }
        return .terminateLater
    }

    /// Is the server generating right now?
    func checkBusy(_ done: @escaping (Bool) -> Void) {
        if isComfy {
            var req = URLRequest(url: serverURL.appendingPathComponent("queue"))
            req.timeoutInterval = 3
            URLSession.shared.dataTask(with: req) { data, _, _ in
                let queue = data.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]
                let busy = ["queue_running", "queue_pending"].contains { !((queue?[$0] as? [Any])?.isEmpty ?? true) }
                DispatchQueue.main.async { done(busy) }
            }.resume()
        } else {
            let js = """
            typeof gradioApp === 'function' && ['txt2img', 'img2img', 'extras'].some(function (t) {
                var b = gradioApp().getElementById(t + '_interrupt');
                return !!b && b.style.display === 'block';
            })
            """
            web.evaluateJavaScript(js) { result, _ in done(result as? Bool == true) }
        }
    }

    // MARK: - Menu actions

    @objc func restartServer() {
        if server == nil {
            // Nothing of ours is running: connect to an outside server, or start one.
            connectOrStart()
            return
        }
        showCover("Restarting the server…", "")
        stopServer { self.startServer() }
    }

    @objc func reloadPage() { if cover.isHidden { web.reload() } }
    @objc func zoomIn() { web.pageZoom = min(web.pageZoom + 0.1, 2.0) }
    @objc func zoomOut() { web.pageZoom = max(web.pageZoom - 0.1, 0.5) }
    @objc func zoomReset() { web.pageZoom = 1.0 }
    @objc func openInBrowser() { NSWorkspace.shared.open(serverURL) }
    @objc func openOutputs() { openFolder(config.outputs) }
    @objc func openModels() { openFolder(config.models) }
    @objc func openLog() { NSWorkspace.shared.open(logURL) }

    func openFolder(_ sub: String) {
        let url = serverDir.appendingPathComponent(sub)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    func buildMenus() {
        let main = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let item = NSMenuItem()
            let m = NSMenu(title: title)
            item.submenu = m
            main.addItem(item)
            return m
        }
        @discardableResult
        func add(_ m: NSMenu, _ title: String, _ action: Selector, _ key: String = "",
                 _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = m.addItem(withTitle: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            return i
        }
        let app = menu(config.name)
        add(app, "About \(config.name)", #selector(NSApplication.orderFrontStandardAboutPanel(_:)))
        app.addItem(.separator())
        add(app, "Hide \(config.name)", #selector(NSApplication.hide(_:)), "h")
        add(app, "Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option])
        app.addItem(.separator())
        add(app, "Quit \(config.name)", #selector(NSApplication.terminate(_:)), "q")

        let file = menu("File")
        add(file, "Open Images Folder", #selector(openOutputs), "o",
            config.outputsShortcutNeedsShift ? [.command, .shift] : .command)
        add(file, "Open Models Folder", #selector(openModels), "m", [.command, .shift])
        add(file, "Open in Browser", #selector(openInBrowser), "b", [.command, .shift])
        file.addItem(.separator())
        add(file, "Close Window", #selector(NSWindow.performClose(_:)), "w")

        let edit = menu("Edit")
        add(edit, "Undo", Selector(("undo:")), "z")
        add(edit, "Redo", Selector(("redo:")), "z", [.command, .shift])
        edit.addItem(.separator())
        add(edit, "Cut", #selector(NSText.cut(_:)), "x")
        add(edit, "Copy", #selector(NSText.copy(_:)), "c")
        add(edit, "Paste", #selector(NSText.paste(_:)), "v")
        add(edit, "Select All", #selector(NSText.selectAll(_:)), "a")

        let view = menu("View")
        add(view, "Reload", #selector(reloadPage), "r")
        view.addItem(.separator())
        add(view, "Actual Size", #selector(zoomReset), "0")
        add(view, "Zoom In", #selector(zoomIn), "=")
        add(view, "Zoom Out", #selector(zoomOut), "-")
        view.addItem(.separator())
        add(view, "Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control])

        let srv = menu("Server")
        add(srv, "Restart Server", #selector(restartServer))
        add(srv, "Open Log File", #selector(openLog), "l")

        let win = menu("Window")
        add(win, "Minimize", #selector(NSWindow.performMiniaturize(_:)), "m")
        add(win, "Zoom", #selector(NSWindow.performZoom(_:)))
        NSApp.windowsMenu = win
        NSApp.mainMenu = main
    }

    // MARK: - Web view

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        pageLoaded = true
        loadRetries = 0
        spinner.stopAnimation(nil)
        cover.isHidden = true
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        pageLoaded = false
        // Our server may be restarting itself (ComfyUI-Manager's Restart button): keep trying for a minute.
        if server?.isRunning == true && loadRetries < 30 {
            loadRetries += 1
            showCover("Waiting for the server…", "")
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self.loadUI() }
            return
        }
        showError("Could not open the interface", error.localizedDescription)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { webView.reload() }

    func isLocal(_ url: URL) -> Bool {
        ["127.0.0.1", "localhost"].contains(url.host ?? "") || ["blob", "data", "about"].contains(url.scheme ?? "")
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload {
            // Files from other sites (multi-gigabyte model downloads) go to the browser, which shows progress.
            if let url = action.request.url, !isLocal(url) {
                NSWorkspace.shared.open(url)
                decisionHandler(.cancel)
            } else {
                decisionHandler(.download)
            }
            return
        }
        if let url = action.request.url, action.navigationType == .linkActivated, !isLocal(url) {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        let disposition = (response.response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Disposition") ?? ""
        if !response.canShowMIMEType || disposition.lowercased().hasPrefix("attachment") {
            decisionHandler(.download)
        } else {
            decisionHandler(.allow)
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        // The web UI calls every image "image"; use the real file name (it carries the seed) when there is one.
        var name = suggestedFilename
        let real = response.url?.scheme == "http" ? response.url!.lastPathComponent : ""
        if (name as NSString).deletingPathExtension == "image", !(real as NSString).pathExtension.isEmpty {
            name = real
        } else if (name as NSString).pathExtension.isEmpty,
                  let mime = response.mimeType, let ext = UTType(mimeType: mime)?.preferredFilenameExtension {
            name += "." + ext
        }
        let panel = NSSavePanel()
        panel.isExtensionHidden = false
        panel.nameFieldStringValue = name
        panel.beginSheetModal(for: window) { r in
            guard r == .OK, let url = panel.url else { completionHandler(nil); return }
            try? FileManager.default.removeItem(at: url)   // the panel already asked about replacing
            completionHandler(url)
        }
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url, ["http", "https"].contains(url.scheme ?? "") {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.beginSheetModal(for: window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let a = NSAlert()
        a.messageText = message
        a.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in completionHandler(r == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        let a = NSAlert()
        a.messageText = prompt
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = defaultText ?? ""
        a.accessoryView = field
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in
            completionHandler(r == .alertFirstButtonReturn ? field.stringValue : nil)
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
