import Foundation

/// Resumable, background-capable downloader for the 3.05 GB model package.
///
/// Build 2 design (replaces Build 1's foreground URLSession, which kept no
/// partial state and restarted from byte 0 after any interruption):
///
/// - The transfer runs on a **background URLSession** in 32 MiB chunks; each
///   chunk is one download task carrying an explicit HTTP `Range` header.
///   iOS keeps background-session transfers running while the app is
///   suspended and relaunches the app to deliver completion events.
/// - Completed chunks are appended to `Documents/model.zip.partial`. That
///   file is the resume anchor: it is never deleted by a failure and
///   survives app termination and relaunch. Only whole, size-verified
///   chunks are ever appended.
/// - If a chunk task fails and iOS hands back resume data, it is persisted
///   (`Documents/model-chunk.resumeData`) and the next attempt resumes that
///   chunk from it. If the resumed chunk fails verification, or no resume
///   data exists, the next attempt falls back to a plain Range request
///   starting at the partial file's byte count. A 200 answer to a ranged
///   request restarts the attempt cleanly from byte 0 (and is logged).
/// - HF Range support was verified against the live package URL on
///   2026-12-06: `Range: bytes=1000000-1000099` returned HTTP 206 with
///   exactly 100 bytes through the huggingface.co resolve redirect
///   (Accept-Ranges: bytes on the CDN response).
final class DownloadManager: NSObject, URLSessionDownloadDelegate {

    static let shared = DownloadManager()
    static let sessionIdentifier = "com.andrepato.coremlharness.modeldownload"
    static let chunkLength: Int64 = 32 * 1024 * 1024
    /// Fallback so delegate callbacks are sane even in the brief window
    /// before the engine configures the manager. HarnessEngine overrides
    /// this with its own constant (same value) at init.
    static let defaultExpectedBytes: Int64 = 3_052_964_832

    // MARK: - Per-package storage (Build 3)

    /// Build 3 downloads TWO packages (Apple's + our fp16 conversion).
    /// The chunk/resume engine is unchanged from Build 2; only the on-disk
    /// file names are namespaced per package so each package keeps its own
    /// partial + state + resume data. The engine guarantees configure() is
    /// only ever called with a different prefix while no task is live
    /// (the picker is locked during a download), so bookkeeping can be
    /// re-anchored to the newly selected package's persisted state.
    private(set) var storagePrefix: String = "model-apple"

    /// The prefix for whichever package the user had selected last —
    /// the AppDelegate bootstraps this manager before the engine exists,
    /// so the initial prefix comes from the same persisted selection the
    /// engine will read.
    static var initialStoragePrefix: String {
        let id = UserDefaults.standard.string(forKey: "selectedPackageID") ?? ModelPackage.apple.id
        return ModelPackage.named(id).storagePrefix
    }

    enum StartOutcome {
        case alreadyActive
        case alreadyComplete
        case started(attempt: Int, fromBytes: Int64, viaResumeData: Bool)
    }

    // MARK: - Configuration & callbacks

    private(set) var targetURL: URL?
    private(set) var expectedBytes: Int64 = DownloadManager.defaultExpectedBytes

    var onLog: ((String) -> Void)?
    var onProgress: ((_ downloaded: Int64, _ total: Int64, _ mbps: Double) -> Void)?
    var onBecameActive: (() -> Void)?
    var onComplete: ((_ file: URL) -> Void)?
    var onFailure: ((_ message: String, _ partialBytes: Int64) -> Void)?

    /// Stored by the app delegate from
    /// `application(_:handleEventsForBackgroundURLSession:completionHandler:)`
    /// and invoked from `urlSessionDidFinishEvents`.
    var backgroundCompletionHandler: (() -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _backgroundCompletionHandler }
        set { stateLock.lock(); _backgroundCompletionHandler = newValue; stateLock.unlock() }
    }
    private var _backgroundCompletionHandler: (() -> Void)?

    // MARK: - Paths

    private var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    var partialURL: URL { documentsURL.appendingPathComponent("\(storagePrefix).zip.partial") }
    private var stateURL: URL { documentsURL.appendingPathComponent("\(storagePrefix)-download-state.json") }
    private var resumeDataURL: URL { documentsURL.appendingPathComponent("\(storagePrefix)-chunk.resumeData") }

    // MARK: - State (mutable fields touched only on `queue`, except the
    // lock-guarded `activeFlag`)

    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.name = "coremlharness.download"
        q.qualityOfService = .userInitiated
        return q
    }()

    private var currentTask: URLSessionDownloadTask?
    private var currentTaskUsedResumeData = false
    private var chunkStart: Int64 = 0
    private var currentChunkLength: Int64 = 0
    private var attempt: Int = 0
    private var completedDelivered = false
    private var completeConsumed = false
    private var cancellingForResume = false
    private var bootstrapped = false

    private let stateLock = NSLock()
    private var _active = false
    var isActive: Bool { stateLock.lock(); defer { stateLock.unlock() }; return _active }
    private func setActive(_ v: Bool) { stateLock.lock(); _active = v; stateLock.unlock() }

    // Speed window (new bytes only — the window baseline is reset whenever a
    // task starts, and deltas are measured within the current task).
    private var windowStart = Date()
    private var windowDownloaded: Int64 = 0
    private var lastReportedDownloaded: Int64 = 0

    // Log lines that arrive before the engine attaches are buffered.
    private var pendingLogs: [String] = []

    private struct PersistedState: Codable {
        var attempt: Int
        var chunkStart: Int64
        var chunkLength: Int64
    }

    private override init() {
        // Load persisted chunk state BEFORE the session exists, so any
        // delegate callback delivered right after launch accounts
        // correctly. The session itself is created lazily by liveSession()
        // because it needs `self` as its delegate.
        storagePrefix = DownloadManager.initialStoragePrefix
        if let s = DownloadManager.loadState(
            from: DownloadManager.stateFileURL(forPrefix: storagePrefix)) {
            attempt = s.attempt
            chunkStart = s.chunkStart
            currentChunkLength = s.chunkLength
        }
        super.init()
    }

    // The one and only background session (exactly one per identifier, as
    // Apple requires). All entry points that reach this run on `queue`.
    private var _sessionWithDelegate: URLSession?
    private func liveSession() -> URLSession {
        if let s = _sessionWithDelegate { return s }
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionIdentifier)
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        config.waitsForConnectivity = true
        config.timeoutIntervalForResource = 7 * 24 * 3600
        config.timeoutIntervalForRequest = 600
        let s = URLSession(configuration: config, delegate: self, delegateQueue: queue)
        _sessionWithDelegate = s
        return s
    }

    private static func stateFileURL(forPrefix prefix: String) -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("\(prefix)-download-state.json")
    }

    // MARK: - Setup

    func configure(url: URL, expectedBytes: Int64) {
        configure(url: url, expectedBytes: expectedBytes, storagePrefix: storagePrefix)
    }

    /// Build 3: point the manager at a (possibly different) package.
    /// A prefix change re-anchors the in-memory bookkeeping to that
    /// package's persisted chunk state; the caller (HarnessEngine)
    /// guarantees no task is live when the prefix changes.
    func configure(url: URL, expectedBytes: Int64, storagePrefix: String) {
        targetURL = url
        self.expectedBytes = expectedBytes
        guard storagePrefix != self.storagePrefix else { return }
        self.storagePrefix = storagePrefix
        currentTask = nil
        currentTaskUsedResumeData = false
        completedDelivered = false
        completeConsumed = false
        cancellingForResume = false
        lastReportedDownloaded = 0
        if let s = DownloadManager.loadState(from: stateURL) {
            attempt = s.attempt
            chunkStart = s.chunkStart
            currentChunkLength = s.chunkLength
        } else {
            attempt = 0
            chunkStart = 0
            currentChunkLength = 0
        }
        log("download manager reconfigured for package storage '\(storagePrefix)'; partial on disk: \(partialBytes()) of \(expectedBytes) bytes")
    }

    func attach(onLog: @escaping (String) -> Void,
                onProgress: @escaping (Int64, Int64, Double) -> Void,
                onBecameActive: @escaping () -> Void,
                onComplete: @escaping (URL) -> Void,
                onFailure: @escaping (String, Int64) -> Void) {
        self.onLog = onLog
        self.onProgress = onProgress
        self.onBecameActive = onBecameActive
        self.onComplete = onComplete
        self.onFailure = onFailure
        if !pendingLogs.isEmpty {
            let buffered = pendingLogs
            pendingLogs.removeAll()
            for line in buffered { onLog(line) }
        }
    }

    /// Called from the app delegate at launch: forces session creation and
    /// re-adopts a transfer the system kept running while the app was dead.
    func bootstrap() {
        queue.addOperation { [weak self] in
            guard let self, !self.bootstrapped else { return }
            self.bootstrapped = true
            let s = self.liveSession()
            self.sanitizeChunkState()
            s.getAllTasks { tasks in
                // Runs on the session's delegate queue (serial `queue`).
                if self.currentTask == nil,
                   let task = tasks.compactMap({ $0 as? URLSessionDownloadTask }).first {
                    self.currentTask = task
                    self.setActive(true)
                    self.resetWindow()
                    self.log("adopted in-flight background download task from a previous launch; partial on disk: \(self.partialBytes()) bytes")
                    self.onBecameActive?()
                }
            }
        }
    }

    /// One-shot state sync for a freshly attached engine.
    func reportCurrentState() {
        queue.addOperation { [weak self] in
            guard let self else { return }
            if self.completedDelivered && !self.completeConsumed {
                self.completeConsumed = true
                self.onComplete?(self.partialURL)
                return
            }
            if self.isActive {
                self.onBecameActive?()
            } else if self.partialBytes() > 0 {
                self.onProgress?(self.partialBytes(), self.expectedBytes, 0)
            }
        }
    }

    // MARK: - Logging

    private func log(_ line: String) {
        if let onLog {
            onLog(line)
        } else {
            pendingLogs.append(line)
            if pendingLogs.count > 200 { pendingLogs.removeFirst() }
        }
    }

    // MARK: - File helpers

    func partialBytes() -> Int64 {
        fileSize(partialURL)
    }

    private func fileSize(_ url: URL) -> Int64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let n = attrs[.size] as? NSNumber else { return 0 }
        return n.int64Value
    }

    private func persistState() {
        let s = PersistedState(attempt: attempt, chunkStart: chunkStart, chunkLength: currentChunkLength)
        if let data = try? JSONEncoder().encode(s) {
            try? data.write(to: stateURL, options: .atomic)
        }
    }

    private static func loadState(from url: URL) -> PersistedState? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PersistedState.self, from: data)
    }

    private func truncatePartial() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: partialURL.path) { try fm.removeItem(at: partialURL) }
        fm.createFile(atPath: partialURL.path, contents: nil)
    }

    private func appendFile(at src: URL, to dst: URL) throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: dst.path) { fm.createFile(atPath: dst.path, contents: nil) }
        let input = try FileHandle(forReadingFrom: src)
        defer { try? input.close() }
        let output = try FileHandle(forWritingTo: dst)
        defer { try? output.close() }
        _ = try output.seekToEnd()
        while true {
            let block = try input.read(upToCount: 1 << 20) ?? Data()
            if block.isEmpty { break }
            try output.write(contentsOf: block)
        }
    }

    private func resumedBytes(in resumeData: Data) -> Int64 {
        guard let dict = try? PropertyListSerialization.propertyList(from: resumeData, options: [], format: nil) as? [String: Any],
              let n = dict["NSURLSessionResumeBytesReceived"] as? NSNumber else { return 0 }
        return n.int64Value
    }

    // MARK: - Chunk engine

    private func sanitizeChunkState() {
        let partial = partialBytes()
        if chunkStart < 0 || chunkStart > partial {
            // Bookkeeping disagrees with the bytes on disk (e.g. the
            // interrupted chunk started beyond the partial): any resume
            // data for it is meaningless — drop it and re-anchor.
            if chunkStart > partial {
                try? FileManager.default.removeItem(at: resumeDataURL)
            }
            chunkStart = partial
        }
        let remaining = expectedBytes - chunkStart
        if currentChunkLength <= 0 || currentChunkLength > remaining {
            currentChunkLength = min(Self.chunkLength, max(remaining, 0))
        }
    }

    private func resetWindow() {
        windowStart = Date()
        windowDownloaded = lastReportedDownloaded
    }

    func startOrResume(completion: @escaping (StartOutcome) -> Void) {
        queue.addOperation { [weak self] in
            guard let self else { return }
            if self.isActive { completion(.alreadyActive); return }
            guard let target = self.targetURL else {
                self.log("startOrResume called before configure() — ignored")
                completion(.alreadyActive)
                return
            }
            _ = target
            if self.expectedBytes > 0 && self.partialBytes() >= self.expectedBytes {
                self.deliverComplete()
                completion(.alreadyComplete)
                return
            }
            self.attempt += 1
            self.completedDelivered = false
            self.sanitizeChunkState()
            if let data = try? Data(contentsOf: self.resumeDataURL), !data.isEmpty {
                let already = self.resumedBytes(in: data)
                self.log("attempt \(self.attempt): resuming via RESUME DATA (\(data.count) bytes; chunk at \(self.chunkStart) had \(already) bytes received); partial on disk: \(self.partialBytes()) of \(self.expectedBytes) bytes")
                let task = self.liveSession().downloadTask(withResumeData: data)
                self.currentTask = task
                self.currentTaskUsedResumeData = true
                self.setActive(true)
                self.resetWindow()
                self.persistState()
                task.resume()
                self.onBecameActive?()
                completion(.started(attempt: self.attempt, fromBytes: self.partialBytes(), viaResumeData: true))
                return
            }
            self.startChunk()
            completion(.started(attempt: self.attempt, fromBytes: self.partialBytes(), viaResumeData: false))
        }
    }

    private func startChunk() {
        guard let target = targetURL else { return }
        let partial = partialBytes()
        chunkStart = partial
        let remaining = expectedBytes - partial
        guard remaining > 0 else { deliverComplete(); return }
        currentChunkLength = min(Self.chunkLength, remaining)
        currentTaskUsedResumeData = false
        var request = URLRequest(url: target)
        let end = partial + currentChunkLength - 1
        request.setValue("bytes=\(partial)-\(end)", forHTTPHeaderField: "Range")
        let task = liveSession().downloadTask(with: request)
        currentTask = task
        setActive(true)
        persistState()
        resetWindow()
        log("attempt \(attempt): chunk via RANGE bytes=\(partial)-\(end) (\(currentChunkLength) bytes); partial on disk: \(partial) of \(expectedBytes) bytes")
        onBecameActive?()
        task.resume()
    }

    private func deliverComplete() {
        guard !completedDelivered else { return }
        completedDelivered = true
        setActive(false)
        currentTask = nil
        currentTaskUsedResumeData = false
        try? FileManager.default.removeItem(at: resumeDataURL)
        try? FileManager.default.removeItem(at: stateURL)
        log("download complete: \(partialBytes()) bytes (expected \(expectedBytes))")
        if let onComplete {
            completeConsumed = true
            onComplete(partialURL)
        }
    }

    private func failAttempt(_ message: String) {
        setActive(false)
        currentTask = nil
        currentTaskUsedResumeData = false
        persistState()
        onFailure?(message, partialBytes())
    }

    /// Cancel the in-flight chunk, capturing resume data (used when the
    /// BGContinuedProcessingTask expires or the user/system cancels it).
    func cancelCurrentTaskProducingResumeData(reason: String) {
        queue.addOperation { [weak self] in
            guard let self, let task = self.currentTask else { return }
            self.cancellingForResume = true
            self.log("cancelling current chunk (\(reason)) — requesting resume data; partial kept at \(self.partialBytes()) bytes")
            task.cancel { [weak self] data in
                guard let self else { return }
                if let data, !data.isEmpty {
                    try? data.write(to: self.resumeDataURL, options: .atomic)
                    self.log("resume data captured on cancel (\(data.count) bytes)")
                }
            }
        }
    }

    /// User deleted the model: cancel everything and remove all artifacts.
    func cancelAndDeleteAll() {
        queue.addOperation { [weak self] in
            guard let self else { return }
            self.currentTask?.cancel()
            self.currentTask = nil
            self.setActive(false)
            let fm = FileManager.default
            try? fm.removeItem(at: self.partialURL)
            try? fm.removeItem(at: self.stateURL)
            try? fm.removeItem(at: self.resumeDataURL)
            self.attempt = 0
            self.chunkStart = 0
            self.currentChunkLength = 0
            self.lastReportedDownloaded = 0
            self.completedDelivered = false
            self.completeConsumed = false
            self.log("download state cleared (partial deleted by user action)")
        }
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        let downloaded = min(expectedBytes, chunkStart + totalBytesWritten)
        let now = Date()
        let dt = now.timeIntervalSince(windowStart)
        if dt >= 0.5 {
            let mbps = Double(downloaded - windowDownloaded) / dt / 1_048_576
            windowStart = now
            windowDownloaded = downloaded
            let reported = max(downloaded, lastReportedDownloaded)
            lastReportedDownloaded = reported
            onProgress?(reported, expectedBytes, max(mbps, 0))
        }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        // If this task isn't the tracked one and we have none, adopt it —
        // this happens when the system relaunches the app for a transfer
        // that finished while the app was dead.
        if let current = currentTask, downloadTask !== current {
            log("ignoring finish event for an untracked download task")
            return
        }
        if currentTask == nil {
            currentTask = downloadTask
            sanitizeChunkState()
        }
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? -1

        if chunkStart > partialBytes() {
            log("chunk bookkeeping inconsistent (chunkStart \(chunkStart) > partial \(partialBytes())) — discarding chunk, will retry via Range")
            try? FileManager.default.removeItem(at: resumeDataURL)
            failAttempt("Chunk bookkeeping mismatch — tap Resume to retry from the bytes on disk")
            return
        }

        do {
            if status == 200 && chunkStart > 0 {
                // Server ignored the Range header and sent the whole file.
                log("server answered 200 to a Range request at offset \(chunkStart) — restarting attempt cleanly from byte 0")
                try truncatePartial()
                chunkStart = 0
            }
            let tempSize = fileSize(location)
            if status == 206 {
                guard tempSize == currentChunkLength else {
                    log("chunk size mismatch: got \(tempSize) bytes, expected \(currentChunkLength) — discarding chunk; next attempt retries via Range")
                    try? FileManager.default.removeItem(at: resumeDataURL)
                    failAttempt("Chunk size mismatch (\(tempSize) != \(currentChunkLength))")
                    return
                }
                try appendFile(at: location, to: partialURL)
            } else if status == 200 {
                guard tempSize <= expectedBytes - chunkStart else {
                    log("200 response larger than the remaining file (\(tempSize) bytes) — discarding")
                    failAttempt("Unexpected oversized response")
                    return
                }
                try appendFile(at: location, to: partialURL)
                log("accepted \(tempSize) bytes from a 200 response")
            } else if status == 416 && chunkStart > 0 {
                log("server answered 416 for a Range request at offset \(chunkStart) — partial may be stale; restarting attempt cleanly from byte 0")
                try truncatePartial()
                chunkStart = 0
                currentTask = nil
                startChunk()
                return
            } else {
                log("chunk failed: HTTP \(status)")
                failAttempt("HTTP \(status)")
                return
            }
        } catch {
            log("chunk append FAILED: \(error.localizedDescription) — partial kept at \(partialBytes()) bytes")
            failAttempt(error.localizedDescription)
            return
        }

        try? FileManager.default.removeItem(at: resumeDataURL)
        currentTask = nil
        currentTaskUsedResumeData = false
        let have = partialBytes()
        lastReportedDownloaded = have
        log("chunk complete: \(have) / \(expectedBytes) bytes on disk")
        onProgress?(have, expectedBytes, 0)
        if have >= expectedBytes {
            deliverComplete()
        } else {
            startChunk()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    didCompleteWithError error: Error?) {
        guard let error else { return } // success is handled in didFinishDownloadingTo
        guard let downloadTask = task as? URLSessionDownloadTask,
              let current = currentTask, downloadTask === current else { return }
        let nsError = error as NSError

        if cancellingForResume,
           nsError.domain == NSURLErrorDomain, nsError.code == NSURLErrorCancelled {
            cancellingForResume = false
            setActive(false)
            currentTask = nil
            currentTaskUsedResumeData = false
            persistState()
            log("download paused; partial kept at \(partialBytes()) bytes — resume data path will be used on the next attempt if available")
            onFailure?("Download paused — progress saved", partialBytes())
            return
        }

        let wasResumeDataTask = currentTaskUsedResumeData
        if let data = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data, !data.isEmpty {
            try? data.write(to: resumeDataURL, options: .atomic)
            log("download interrupted: \(error.localizedDescription) — RESUME DATA saved (\(data.count) bytes; chunk had \(resumedBytes(in: data)) bytes); partial on disk: \(partialBytes()) bytes. Next attempt resumes via resume data.")
        } else {
            if wasResumeDataTask {
                try? FileManager.default.removeItem(at: resumeDataURL)
                log("download interrupted: \(error.localizedDescription) — the persisted resume data was rejected/expired and has been discarded; partial on disk: \(partialBytes()) bytes. Next attempt resumes via Range.")
            } else {
                log("download interrupted: \(error.localizedDescription) — no resume data; partial on disk: \(partialBytes()) bytes. Next attempt resumes via Range.")
            }
        }
        setActive(false)
        currentTask = nil
        currentTaskUsedResumeData = false
        persistState()
        onFailure?(error.localizedDescription, partialBytes())
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        // Keep our Range header across the huggingface.co → CDN redirect.
        var next = request
        if let range = task.originalRequest?.value(forHTTPHeaderField: "Range"),
           next.value(forHTTPHeaderField: "Range") == nil {
            next.setValue(range, forHTTPHeaderField: "Range")
        }
        completionHandler(next)
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        let handler = backgroundCompletionHandler
        backgroundCompletionHandler = nil
        handler?()
    }
}
