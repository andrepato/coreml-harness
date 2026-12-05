import Foundation
import CoreML
import StableDiffusion
import ZIPFoundation
import UIKit
import Photos

/// Phase 0 harness engine: downloads Apple's pre-converted SDXL iOS package,
/// runs MLStableDiffusionPipeline (XL) on it, and measures everything the
/// spike scope asks for: load/compile time, per-step time, decode time,
/// peak memory footprint, total time. All measurements are also written to
/// a shareable diagnostics log (Documents/harness-log.txt).
@MainActor
final class HarnessEngine: ObservableObject {

    // MARK: - Package identity (Apple's stock pre-converted iOS package)

    static let packageRepo = "apple/coreml-stable-diffusion-xl-base-ios"
    static let packageVariant = "split_einsum_compiled (SPLIT_EINSUM, MBP ~4.04-bit UNet, fp16-fix VAE)"
    static let packageZipName = "coreml-stable-diffusion-xl-base-ios_split_einsum_compiled.zip"
    static let packageZipBytes: Int64 = 3_052_964_832
    static let packageURL = URL(string: "https://huggingface.co/apple/coreml-stable-diffusion-xl-base-ios/resolve/main/coreml-stable-diffusion-xl-base-ios_split_einsum_compiled.zip")!
    static let resourcesDirName = "coreml-stable-diffusion-xl-base-ios_split_einsum_compiled"
    static let bakedSize = "768x768 (latent 96x96, baked at conversion)"
    static let computeUnitsLabel = "cpuAndNeuralEngine (VAE decoder is forced to cpuAndGPU by Apple's pipeline)"

    // MARK: - State

    enum ModelState: Equatable {
        case missing
        case downloading
        case unzipping
        case ready
        case failed(String)
    }

    @Published var modelState: ModelState = .missing
    @Published var downloadFraction: Double = 0
    @Published var downloadMBps: Double = 0
    @Published var isGenerating = false
    @Published var currentStep: Int = 0
    @Published var totalSteps: Int = 0
    @Published var elapsed: Double = 0
    @Published var lastStepSeconds: Double = 0
    @Published var generatedImage: UIImage? = nil
    @Published var report: String = "No run yet."
    @Published var logText: String = ""
    @Published var statusLine: String = ""

    // Generation settings (bound to the UI)
    @Published var prompt: String = "Swedish Girl"
    @Published var stepCount: Int = 20
    @Published var reduceMemory: Bool = false
    let seed: UInt32 = 42
    let guidanceScale: Float = 7.0

    private var downloadDelegate: DownloadDelegate?
    private var logFileURL: URL

    // MARK: - Paths

    private var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    private var zipURL: URL { documentsURL.appendingPathComponent("model.zip") }
    private var resourcesURL: URL {
        documentsURL.appendingPathComponent("coreml-sdxl-ios")
            .appendingPathComponent(Self.resourcesDirName)
    }
    var logURL: URL { logFileURL }

    init() {
        logFileURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("harness-log.txt")
        if let existing = try? String(contentsOf: logFileURL, encoding: .utf8) {
            logText = existing
        }
        refreshModelState()
        log("=== CoreML Harness launch ===")
        log("device: \(Self.hardwareModel()) / \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        log("package: \(Self.packageRepo) — \(Self.packageVariant)")
        log("baked size: \(Self.bakedSize); compute units: \(Self.computeUnitsLabel)")
    }

    func refreshModelState() {
        if resourcesAreComplete() {
            modelState = .ready
        } else if modelState != .downloading && modelState != .unzipping {
            modelState = .missing
        }
    }

    private func resourcesAreComplete() -> Bool {
        let fm = FileManager.default
        let expected = ["TextEncoder.mlmodelc", "TextEncoder2.mlmodelc",
                        "UnetChunk1.mlmodelc", "UnetChunk2.mlmodelc",
                        "VAEDecoder.mlmodelc", "vocab.json", "merges.txt"]
        return expected.allSatisfy { fm.fileExists(atPath: resourcesURL.appendingPathComponent($0).path) }
    }

    // MARK: - Logging

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss.SSS"
        return f
    }()

    func log(_ line: String) {
        let stamped = "[\(Self.timeFormatter.string(from: Date()))] \(line)"
        logText += stamped + "\n"
        if let data = (stamped + "\n").data(using: .utf8) {
            if FileManager.default.fileExists(atPath: logFileURL.path) {
                if let handle = try? FileHandle(forWritingTo: logFileURL) {
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: data)
                    try? handle.close()
                }
            } else {
                try? data.write(to: logFileURL)
            }
        }
    }

    // MARK: - Download + unzip

    func downloadModel() {
        switch modelState {
        case .missing, .failed: break
        default: return
        }
        modelState = .downloading
        downloadFraction = 0
        statusLine = "Downloading model package…"
        log("download start: \(Self.packageURL.absoluteString) (\(Self.packageZipBytes) bytes)")
        let delegate = DownloadDelegate()
        downloadDelegate = delegate
        delegate.onProgress = { [weak self] fraction, mbps in
            Task { @MainActor in
                self?.downloadFraction = fraction
                self?.downloadMBps = mbps
            }
        }
        delegate.onComplete = { [weak self] tempURL, error in
            Task { @MainActor in
                guard let self else { return }
                if let error {
                    self.modelState = .failed("Download failed: \(error.localizedDescription)")
                    self.statusLine = ""
                    self.log("download FAILED: \(error.localizedDescription)")
                    return
                }
                guard let tempURL else {
                    self.modelState = .failed("Download failed: no file")
                    return
                }
                do {
                    let fm = FileManager.default
                    if fm.fileExists(atPath: self.zipURL.path) { try fm.removeItem(at: self.zipURL) }
                    try fm.moveItem(at: tempURL, to: self.zipURL)
                    let size = (try? fm.attributesOfItem(atPath: self.zipURL.path)[.size] as? NSNumber)?.int64Value ?? -1
                    self.log("download complete: \(size) bytes on disk")
                    self.unzipModel()
                } catch {
                    self.modelState = .failed("Saving download failed: \(error.localizedDescription)")
                    self.log("download save FAILED: \(error.localizedDescription)")
                }
            }
        }
        let config = URLSessionConfiguration.default
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        delegate.session = session
        session.downloadTask(with: Self.packageURL).resume()
    }

    private func unzipModel() {
        modelState = .unzipping
        statusLine = "Unzipping model package…"
        log("unzip start")
        let zip = zipURL
        let dest = documentsURL.appendingPathComponent("coreml-sdxl-ios")
        Task.detached(priority: .userInitiated) {
            do {
                let fm = FileManager.default
                if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
                try fm.createDirectory(at: dest, withIntermediateDirectories: true)
                try fm.unzipItem(at: zip, to: dest)
                try? fm.removeItem(at: zip)
                await MainActor.run {
                    if self.resourcesAreComplete() {
                        self.modelState = .ready
                        self.statusLine = ""
                        self.log("unzip complete; resources verified at \(self.resourcesURL.path)")
                    } else {
                        self.modelState = .failed("Unzip finished but resources are incomplete")
                        self.log("unzip INCOMPLETE: expected files missing under \(dest.path)")
                    }
                }
            } catch {
                await MainActor.run {
                    self.modelState = .failed("Unzip failed: \(error.localizedDescription)")
                    self.log("unzip FAILED: \(error.localizedDescription)")
                }
            }
        }
    }

    func deleteModel() {
        let fm = FileManager.default
        try? fm.removeItem(at: documentsURL.appendingPathComponent("coreml-sdxl-ios"))
        try? fm.removeItem(at: zipURL)
        generatedImage = nil
        refreshModelState()
        log("model deleted by user")
    }

    // MARK: - Memory measurement

    nonisolated static func physFootprintBytes() -> Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int64(info.phys_footprint) : -1
    }

    static func hardwareModel() -> String {
        var sysinfo = utsname()
        uname(&sysinfo)
        let machine = withUnsafePointer(to: &sysinfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
        return machine
    }

    private final class PeakSampler {
        var peak: Int64 = 0
        var running = false
        let lock = NSLock()
        func start() {
            lock.lock(); running = true; lock.unlock()
            DispatchQueue.global(qos: .utility).async { [weak self] in
                while true {
                    guard let self else { return }
                    self.lock.lock()
                    let go = self.running
                    self.lock.unlock()
                    if !go { return }
                    let fp = HarnessEngine.physFootprintBytes()
                    self.lock.lock()
                    if fp > self.peak { self.peak = fp }
                    self.lock.unlock()
                    Thread.sleep(forTimeInterval: 0.1)
                }
            }
        }
        func stop() -> Int64 {
            lock.lock(); running = false; let p = peak; lock.unlock()
            return p
        }
    }

    private final class StepCollector {
        var times: [(step: Int, at: Date)] = []
        let lock = NSLock()
        func record(step: Int, at: Date) {
            lock.lock(); times.append((step, at)); lock.unlock()
        }
        func snapshot() -> [(step: Int, at: Date)] {
            lock.lock(); defer { lock.unlock() }
            return times
        }
    }

    // MARK: - Generation

    func generate() {
        guard modelState == .ready, !isGenerating else { return }
        isGenerating = true
        generatedImage = nil
        currentStep = 0
        totalSteps = stepCount
        elapsed = 0
        lastStepSeconds = 0
        statusLine = "Loading model…"

        let resources = resourcesURL
        let promptText = prompt
        let steps = stepCount
        let reduce = reduceMemory
        let seedValue = seed
        let guidance = guidanceScale
        let runNumber = UserDefaults.standard.integer(forKey: "completedRuns") + 1
        let availAtStart = os_proc_available_memory()
        let footprintAtStart = Self.physFootprintBytes()

        log("--- run #\(runNumber) (\(runNumber == 1 ? "COLD: first load includes on-device Core ML compile" : "warm")) ---")
        log("prompt: \"\(promptText)\" steps=\(steps) seed=\(seedValue) guidance=\(guidance) scheduler=DPM-Solver++ (karras) reduceMemory=\(reduce)")
        log("available memory at start: \(availAtStart) bytes; footprint at start: \(footprintAtStart) bytes")

        let sampler = PeakSampler()
        sampler.start()
        let collector = StepCollector()
        let genStart = Date()

        // Monitor loop for live UI progress
        Task { @MainActor in
            while self.isGenerating {
                let snap = collector.snapshot()
                if let last = snap.last {
                    if last.step + 1 > self.currentStep {
                        self.currentStep = last.step + 1
                    }
                    if snap.count >= 2 {
                        let d = last.at.timeIntervalSince(snap[snap.count - 2].at)
                        if d > 0 { self.lastStepSeconds = d }
                    }
                }
                self.elapsed = Date().timeIntervalSince(genStart)
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }

        Task.detached(priority: .userInitiated) {
            var lines: [String] = []
            func note(_ s: String) { lines.append(s) }

            let initStart = Date()
            do {
                let mlConfig = MLModelConfiguration()
                mlConfig.computeUnits = .cpuAndNeuralEngine
                let pipeline = try StableDiffusionXLPipeline(
                    resourcesAt: resources,
                    configuration: mlConfig,
                    reduceMemory: reduce)
                let initSeconds = Date().timeIntervalSince(initStart)
                note(String(format: "pipeline init (tokenizer + model objects): %.2f s", initSeconds))

                let loadStart = Date()
                try pipeline.loadResources()
                let loadSeconds = Date().timeIntervalSince(loadStart)
                note(String(format: "loadResources (%@): %.2f s",
                            runNumber == 1 ? "cold, incl. compile" : "warm", loadSeconds))

                var config = StableDiffusionXLPipeline.Configuration(prompt: promptText)
                config.negativePrompt = ""
                config.stepCount = steps
                config.seed = seedValue
                config.guidanceScale = guidance
                config.schedulerType = .dpmSolverMultistepScheduler
                config.schedulerTimestepSpacing = .karras
                config.useDenoisedIntermediates = false
                config.disableSafety = false

                let images = try pipeline.generateImages(configuration: config) { progress in
                    collector.record(step: progress.step, at: Date())
                    return true
                }
                let genEnd = Date()
                let totalSeconds = genEnd.timeIntervalSince(genStart)

                let times = collector.snapshot()
                var stepDurations: [Double] = []
                var previous = genStart
                for entry in times {
                    stepDurations.append(entry.at.timeIntervalSince(previous))
                    previous = entry.at
                }
                let decodeSeconds = times.isEmpty ? 0 : genEnd.timeIntervalSince(times[times.count - 1].at)
                // Pure per-step stats exclude step 0 (it also carries text encoding).
                let pureSteps = Array(stepDurations.dropFirst())
                let mean = pureSteps.isEmpty ? 0 : pureSteps.reduce(0, +) / Double(pureSteps.count)
                let sortedPure = pureSteps.sorted()
                let median = sortedPure.isEmpty ? 0 : sortedPure[sortedPure.count / 2]
                let peak = sampler.stop()

                note(String(format: "steps completed: %d", times.count))
                if let first = stepDurations.first {
                    note(String(format: "step 0 (incl. text encode): %.2f s", first))
                }
                note(String(format: "per-step mean (steps 1+): %.2f s  median: %.2f s  min: %.2f s  max: %.2f s",
                            mean, median, pureSteps.min() ?? 0, pureSteps.max() ?? 0))
                note(String(format: "VAE decode (after last step): %.2f s", decodeSeconds))
                note(String(format: "TOTAL (init+load+generate+decode): %.2f s", totalSeconds))
                note(String(format: "peak phys_footprint during run: %.0f MB", Double(peak) / 1_048_576))
                note(String(format: "footprint at start: %.0f MB", Double(footprintAtStart) / 1_048_576))

                let cgImage = images.first ?? nil
                await MainActor.run {
                    self.isGenerating = false
                    self.statusLine = ""
                    if let cgImage {
                        self.generatedImage = UIImage(cgImage: cgImage)
                        note("image: \(cgImage.width)x\(cgImage.height) px")
                    } else {
                        note("image: NONE returned (safety checker absent, so this means an empty result)")
                    }
                    let reportText = lines.joined(separator: "\n")
                    self.report = reportText
                    for line in lines { self.log(line) }
                    self.log(String(format: "run #\(runNumber) finished in %.2f s", totalSeconds))
                    UserDefaults.standard.set(runNumber, forKey: "completedRuns")
                }
                pipeline.unloadResources()
            } catch {
                let peak = sampler.stop()
                await MainActor.run {
                    self.isGenerating = false
                    self.statusLine = ""
                    self.report = "Run failed: \(error.localizedDescription)"
                    self.log("run FAILED after \(String(format: "%.1f", Date().timeIntervalSince(genStart)))s: \(error)")
                    self.log(String(format: "peak footprint before failure: %.0f MB", Double(peak) / 1_048_576))
                }
            }
        }
    }

    // MARK: - Save sample image

    func saveToPhotos() {
        guard let image = generatedImage else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                Task { @MainActor in self.log("photo save denied (authorization \(status.rawValue))") }
                return
            }
            PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAsset(from: image)
            } completionHandler: { ok, error in
                Task { @MainActor in
                    self.log(ok ? "sample image saved to Photos" : "photo save failed: \(error?.localizedDescription ?? "?")")
                    if ok { self.statusLine = "Saved to Photos" }
                }
            }
        }
    }
}

// MARK: - Download delegate

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate {
    var session: URLSession?
    var onProgress: ((Double, Double) -> Void)?
    var onComplete: ((URL?, Error?) -> Void)?
    private var startDate = Date()
    private var lastBytes: Int64 = 0
    private var lastTime = Date()

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        let now = Date()
        let dt = now.timeIntervalSince(lastTime)
        if dt >= 0.5 {
            let mbps = Double(totalBytesWritten - lastBytes) / dt / 1_048_576
            lastBytes = totalBytesWritten
            lastTime = now
            let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : HarnessEngine.packageZipBytes
            onProgress?(Double(totalBytesWritten) / Double(total), mbps)
        }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // Must move synchronously-ish: the temp file is deleted after this returns.
        let stash = FileManager.default.temporaryDirectory.appendingPathComponent("model-download.zip")
        try? FileManager.default.removeItem(at: stash)
        do {
            try FileManager.default.moveItem(at: location, to: stash)
            onComplete?(stash, nil)
        } catch {
            onComplete?(nil, error)
        }
        _ = startDate
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        // Success is reported via didFinishDownloadingTo; only forward errors here.
        if let error {
            onComplete?(nil, error)
        }
        session.finishTasksAndInvalidate()
    }
}
