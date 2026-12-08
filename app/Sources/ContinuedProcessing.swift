import Foundation
import BackgroundTasks

/// Facade for the iOS 26 `BGContinuedProcessingTask` that keeps the model
/// package download visible in the system progress UI (top of screen /
/// Dynamic Island) while the app is backgrounded.
///
/// This implements André's standing rule for all his apps (2026-11-29):
/// a long background process must register a BGContinuedProcessingTask so
/// the user gets the visible system popup — an invisible background
/// URLSession alone does not satisfy him. The background URLSession in
/// DownloadManager owns the actual transfer; this task owns the visible
/// progress contract (title, subtitle, Progress) and completes/fails with
/// the download.
///
/// All BackgroundTasks API use is availability-gated to iOS 26; on older
/// systems every method is a no-op and the transfer still runs.
enum ContinuedDownload {

    /// Called when the system or the user cancels/expires the task.
    /// Set by the engine; expected to stop the underlying work cleanly.
    static var onExpiration: (() -> Void)?

    /// Reports (download active, download finished) so a late-delivered
    /// task can be completed with the right result. Set by the engine.
    static var stateProvider: (() -> (active: Bool, finished: Bool))?

    static func registerPersisted() {
        guard #available(iOS 26.0, *) else { return }
        Controller.shared.registerPersisted()
    }

    static func submit(expectedBytes: Int64, subtitle: String, log: @escaping (String) -> Void) {
        guard #available(iOS 26.0, *) else { return }
        Controller.shared.submit(expectedBytes: expectedBytes, subtitle: subtitle, log: log)
    }

    static func update(downloaded: Int64, expected: Int64) {
        guard #available(iOS 26.0, *) else { return }
        Controller.shared.update(downloaded: downloaded, expected: expected)
    }

    static func finish(success: Bool) {
        guard #available(iOS 26.0, *) else { return }
        Controller.shared.finish(success: success)
    }
}

@available(iOS 26.0, *)
private final class Controller {
    static let shared = Controller()

    /// The Info.plist declares the wildcard form of this prefix in
    /// BGTaskSchedulerPermittedIdentifiers; each submission uses a unique
    /// suffix, per Apple's guidance for continued-processing tasks.
    static let identifierPrefix = "com.andrepato.coremlharness.download"
    private static let defaultsKey = "continuedDownloadTaskIdentifier"

    private let lock = NSLock()
    private var registered: Set<String> = []
    private var task: BGContinuedProcessingTask?
    private var identifier: String?
    private var expected: Int64 = 0
    private var completed = false
    private var logger: ((String) -> Void)?

    private func log(_ line: String) { logger?(line) }

    // MARK: - Registration

    /// Re-register the handler for a task submitted by a previous process,
    /// so a system relaunch for that task can deliver it. Called at launch.
    func registerPersisted() {
        guard let id = UserDefaults.standard.string(forKey: Self.defaultsKey) else { return }
        _ = register(id)
    }

    private func register(_ id: String) -> Bool {
        lock.lock()
        if registered.contains(id) { lock.unlock(); return true }
        lock.unlock()
        // Registering the same identifier twice in one process is fatal,
        // hence the bookkeeping set above.
        let ok = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: nil) { [weak self] bgTask in
            guard let self, let continued = bgTask as? BGContinuedProcessingTask else {
                bgTask.setTaskCompleted(success: false)
                return
            }
            self.handle(continued, identifier: id)
        }
        if ok {
            lock.lock()
            registered.insert(id)
            lock.unlock()
        }
        return ok
    }

    // MARK: - Submission

    func submit(expectedBytes: Int64, subtitle: String, log: @escaping (String) -> Void) {
        logger = log
        let id = Self.identifierPrefix + "." + UUID().uuidString
        lock.lock()
        identifier = id
        expected = expectedBytes
        completed = false
        task = nil
        lock.unlock()
        UserDefaults.standard.set(id, forKey: Self.defaultsKey)
        guard register(id) else {
            log("BGContinuedProcessingTask: registration FAILED for \(id) — the download continues, but without the system progress popup")
            return
        }
        let request = BGContinuedProcessingTaskRequest(
            identifier: id,
            title: "Downloading model package",
            subtitle: subtitle)
        request.strategy = .queue
        do {
            try BGTaskScheduler.shared.submit(request)
            log("BGContinuedProcessingTask submitted (\(id)) — system progress popup will show while the app is backgrounded")
        } catch {
            log("BGContinuedProcessingTask submit FAILED: \(error.localizedDescription) — the download continues, but without the system progress popup")
        }
    }

    // MARK: - Task lifecycle

    private func handle(_ continued: BGContinuedProcessingTask, identifier id: String) {
        let persisted = UserDefaults.standard.string(forKey: Self.defaultsKey)
        lock.lock()
        let mine = (id == identifier) || (id == persisted)
        if mine && identifier == nil { identifier = id }
        let expectedSnapshot = expected
        lock.unlock()

        guard mine else {
            continued.setTaskCompleted(success: false)
            return
        }
        // If the download already reached a terminal state before the
        // system delivered this task, complete it with the true result.
        if let state = ContinuedDownload.stateProvider?(), !state.active {
            continued.setTaskCompleted(success: state.finished)
            lock.lock()
            if id == persisted { UserDefaults.standard.removeObject(forKey: Self.defaultsKey) }
            completed = true
            lock.unlock()
            return
        }

        lock.lock()
        task = continued
        if expectedSnapshot > 0 {
            continued.progress.totalUnitCount = expectedSnapshot
        }
        lock.unlock()

        continued.expirationHandler = { [weak self] in
            guard let self else { return }
            self.log("BGContinuedProcessingTask expired or was cancelled (system/user)")
            ContinuedDownload.onExpiration?()
            self.finish(success: false)
        }
        log("BGContinuedProcessingTask is running (\(id))")
    }

    // MARK: - Progress & completion

    func update(downloaded: Int64, expected: Int64) {
        lock.lock()
        let current = task
        if let current, expected > 0 {
            current.progress.totalUnitCount = expected
        }
        lock.unlock()
        guard let current else { return }
        current.progress.completedUnitCount = downloaded
        let pct = expected > 0 ? Int(Double(downloaded) / Double(expected) * 100) : 0
        current.updateTitle("Downloading model package",
                            subtitle: "\(pct)% — \(downloaded / 1_000_000) of \(expected / 1_000_000) MB")
    }

    /// Exactly-once completion; safe to call from any terminal path.
    func finish(success: Bool) {
        lock.lock()
        if completed { lock.unlock(); return }
        completed = true
        let current = task
        task = nil
        identifier = nil
        lock.unlock()
        UserDefaults.standard.removeObject(forKey: Self.defaultsKey)
        current?.setTaskCompleted(success: success)
    }
}
