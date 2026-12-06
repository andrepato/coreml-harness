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

    /// Bytes safely on disk in the partial download (Build 2 resume).
    @Published var partialBytes: Int64 = 0
    /// Bytes that were already on disk when the current attempt started.
    @Published var resumedFromBytes: Int64 = 0

    private var logFileURL: URL

    static func mbText(_ bytes: Int64) -> String {
        let v = Double(bytes) / 1_000_000
        return v >= 100 ? String(format: "%.0f", v) : String(format: "%.1f", v)
    }
    var totalMBText: String { Self.mbText(Self.packageZipBytes) }
    var partialMBText: String { Self.mbText(partialBytes) }
    var resumedMBText: String { Self.mbText(resumedFromBytes) }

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
        wireDownloadManager()
        refreshModelState()
        log("=== CoreML Harness launch ===")
        log("device: \(Self.hardwareModel()) / \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        log("package: \(Self.packageRepo) — \(Self.packageVariant)")
        log("baked size: \(Self.bakedSize); compute units: \(Self.computeUnitsLabel)")
        let partial = DownloadManager.shared.partialBytes()
        partialBytes = partial
        if partial > 0 && modelState != .ready {
            log("partial download detected at launch: \(partial) of \(Self.packageZipBytes) bytes on disk — resume available")
        }
        DownloadManager.shared.reportCurrentState()
    }

    // MARK: - Download manager wiring (Build 2: background + resumable)

    private func wireDownloadManager() {
        let manager = DownloadManager.shared
        manager.configure(url: Self.packageURL, expectedBytes: Self.packageZipBytes)
        manager.attach(
            onLog: { [weak self] line in
                self?.log(line)
            },
            onProgress: { [weak self] downloaded, total, mbps in
                Task { @MainActor in
                    guard let self else { return }
                    self.partialBytes = downloaded
                    self.downloadFraction = total > 0 ? Double(downloaded) / Double(total) : 0
                    self.downloadMBps = mbps
                    ContinuedDownload.update(downloaded: downloaded, expected: total)
                }
            },
            onBecameActive: { [weak self] in
                Task { @MainActor in
                    guard let self else { return }
                    if self.modelState != .ready && self.modelState != .unzipping {
                        self.modelState = .downloading
                        self.statusLine = "Downloading model package…"
                    }
                }
            },
            onComplete: { [weak self] file in
                Task { @MainActor in
                    self?.handleDownloadedFile(file)
                }
            },
            onFailure: { [weak self] message, partial in
                Task { @MainActor in
                    guard let self else { return }
                    self.partialBytes = partial
                    self.modelState = .failed("Download failed: \(message)")
                    self.statusLine = ""
                    ContinuedDownload.finish(success: false)
                }
            })
        ContinuedDownload.onExpiration = {
            DownloadManager.shared.cancelCurrentTaskProducingResumeData(
                reason: "BGContinuedProcessingTask expiration/cancel")
        }
        ContinuedDownload.stateProvider = { [weak self] in
            (active: DownloadManager.shared.isActive, finished: self?.modelState == .ready)
        }
    }

    private func handleDownloadedFile(_ file: URL) {
        ContinuedDownload.finish(success: true)
        do {
            let fm = FileManager.default
            if fm.fileExists(atPath: zipURL.path) { try fm.removeItem(at: zipURL) }
            try fm.moveItem(at: file, to: zipURL)
            let size = (try? fm.attributesOfItem(atPath: zipURL.path)[.size] as? NSNumber)?.int64Value ?? -1
            log("download complete: \(size) bytes on disk (expected \(Self.packageZipBytes))")
            partialBytes = 0
            resumedFromBytes = 0
            unzipModel()
        } catch {
            modelState = .failed("Saving download failed: \(error.localizedDescription)")
            log("download save FAILED: \(error.localizedDescription)")
        }
    }

    func refreshModelState() {
        if resourcesAreComplete() {
            modelState = .ready
        } else if modelState != .downloading && modelState != .unzipping {
            modelState = .missing
        }
        if modelState != .downloading {
            partialBytes = DownloadManager.shared.partialBytes()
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
        let already = DownloadManager.shared.partialBytes()
        resumedFromBytes = already
        partialBytes = already
        modelState = .downloading
        downloadFraction = Self.packageZipBytes > 0 ? Double(already) / Double(Self.packageZipBytes) : 0
        statusLine = already > 0 ? "Resuming download…" : "Downloading model package…"
        log("download start requested: \(Self.packageURL.absoluteString) (\(Self.packageZipBytes) bytes); already on disk: \(already) bytes")
        DownloadManager.shared.startOrResume { [weak self] outcome in
            Task { @MainActor in
                guard let self else { return }
                switch outcome {
                case .started(_, let fromBytes, _):
                    self.resumedFromBytes = fromBytes
                    // User-initiated start: register the continued-
                    // processing task so the system progress popup shows
                    // while the app is backgrounded (André's standing
                    // rule, 2026-11-29).
                    ContinuedDownload.submit(expectedBytes: Self.packageZipBytes,
                                             log: { [weak self] line in self?.log(line) })
                case .alreadyActive, .alreadyComplete:
                    break
                }
            }
        }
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
        DownloadManager.shared.cancelAndDeleteAll()
        ContinuedDownload.finish(success: false)
        partialBytes = 0
        resumedFromBytes = 0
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

// Build 1's foreground DownloadDelegate was removed in Build 2: downloads
// are owned by DownloadManager (background URLSession, chunked, resumable).
