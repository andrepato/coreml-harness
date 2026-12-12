import Foundation
import CoreML
import CryptoKit
import StableDiffusion
import ZIPFoundation
import UIKit
import Photos

/// A downloadable model package the harness can run. Builds 3/4 have
/// three SDXL packages forming the Phase 1 controlled experiment:
/// identical model, identical recipe (SPLIT_EINSUM, chunked UNet,
/// 96x96 latent, fp16-fix VAE) — the ONLY difference is weight
/// precision. The 6-bit package is the iPhone recipe: it targets the
/// 6 GB iPhone 12 Pro, so reduceMemory defaults ON while it is the
/// active package. Build 5 adds a fourth package, SD 1.5, for the
/// 4 GB iPhone 13: SDXL in any precision is jetsam-killed during
/// pipeline load there (the app gets only ~2.13 GB), so the smaller
/// 1.x model is the tier that fits.
struct ModelPackage {
    let id: String
    let pickerLabel: String
    let repoLabel: String
    let variantLabel: String
    let zipBytes: Int64
    /// Pinned SHA-256 of the zip. The assembled download is verified
    /// against it before unzipping (Build 5): a match means the zip is
    /// good, so an unzip failure keeps it and offers a retry without
    /// re-downloading; a mismatch discards it.
    let zipSHA256: String
    let zipURL: URL
    let storagePrefix: String
    /// Documents sub-directory holding everything for this package.
    let resourcesRootName: String
    /// Top folder inside the zip (and inside resourcesRootName after unzip).
    let resourcesDirName: String
    /// True when the zip ships .mlpackage files that must be compiled to
    /// .mlmodelc on-device before the pipeline will load them.
    let needsCompile: Bool
    /// The models (base names, no extension) that make up this package's
    /// resource set — the completeness manifest for the extracted and
    /// compiled directories, and the compile loop's work list.
    let modelNames: [String]
    /// Baked image size, fixed at conversion time.
    let bakedSizeLabel: String
    /// True for SDXL packages (StableDiffusionXLPipeline); false for
    /// SD 1.x (StableDiffusionPipeline).
    let isXL: Bool
    /// Package-driven default for the reduce-memory toggle, applied when
    /// the package becomes active (the user can still flip it after).
    let reduceMemoryDefault: Bool
    /// SD 1.5 only: the zip ships a SafetyChecker.mlmodelc. The harness
    /// never safety-checks (the SDXL packages ship none), so for SD 1.5
    /// the pipeline is created with disableSafety to skip loading it
    /// and save memory on the 4 GB phone.
    let disablesSafetyChecker: Bool

    var sizeText: String { String(format: "%.2f GB", Double(zipBytes) / 1_000_000_000) }

    /// Resource manifest shared by all three SDXL packages.
    static let xlModelNames = ["TextEncoder", "TextEncoder2", "UnetChunk1", "UnetChunk2", "VAEDecoder"]
    static let xlBakedSize = "768x768 (latent 96x96, baked at conversion)"

    static let apple = ModelPackage(
        id: "apple",
        pickerLabel: "Apple iOS (4-bit)",
        repoLabel: "apple/coreml-stable-diffusion-xl-base-ios",
        variantLabel: "split_einsum_compiled (SPLIT_EINSUM, MBP ~4.04-bit UNet, fp16-fix VAE)",
        zipBytes: 3_052_964_832,
        zipSHA256: "0e6b8d0ae7a1990f0cd31b5bbc8de600c096e54369add395ef21042832424faa",
        zipURL: URL(string: "https://huggingface.co/apple/coreml-stable-diffusion-xl-base-ios/resolve/main/coreml-stable-diffusion-xl-base-ios_split_einsum_compiled.zip")!,
        storagePrefix: "model-apple",
        resourcesRootName: "coreml-sdxl-ios",
        resourcesDirName: "coreml-stable-diffusion-xl-base-ios_split_einsum_compiled",
        needsCompile: false,
        modelNames: xlModelNames,
        bakedSizeLabel: xlBakedSize,
        isXL: true,
        reduceMemoryDefault: false,
        disablesSafetyChecker: false)

    /// Our own conversion of the same stock SDXL base, run on Modal with
    /// apple/ml-stable-diffusion 1.1.0's torch2coreml: fp16, no
    /// palettization. URL/bytes pinned from the Phase 1 manifest
    /// (see ~/workspace/coreml-phase1). PHASE1-PIN
    static let fp16 = ModelPackage(
        id: "fp16",
        pickerLabel: "Ours fp16 (Modal)",
        repoLabel: "stabilityai/stable-diffusion-xl-base-1.0, converted on Modal (Phase 1)",
        variantLabel: "fp16 original (SPLIT_EINSUM, chunked UNet, fp16-fix VAE, NO quantization)",
        zipBytes: 6_880_984_495,
        zipSHA256: "f0ad8d2a594a0e82d9c6678e01e96e08b20954a8d5215c3f2f8bbc58bf4d7616",
        zipURL: URL(string: "https://andre-pato--coreml-sdxl-fp16-serve-serve.us-east.modal.run/coreml-sdxl-fp16.zip")!,
        storagePrefix: "model-fp16",
        resourcesRootName: "coreml-sdxl-fp16",
        resourcesDirName: "coreml-sdxl-fp16_split_einsum",
        needsCompile: true,
        modelNames: xlModelNames,
        bakedSizeLabel: xlBakedSize,
        isXL: true,
        reduceMemoryDefault: false,
        disablesSafetyChecker: false)

    /// The iPhone recipe: our Phase 1 conversion with the text encoders
    /// and UNet chunks palettized to 6 bits (kmeans; the VAE decoder
    /// stays fp16 — ml-stable-diffusion never palettizes it). Sized for
    /// the 6 GB iPhone 12 Pro with reduceMemory. URL/bytes pinned from
    /// the 6-bit manifest (see ~/workspace/coreml-phase1). SIXBIT-PIN
    static let sixBit = ModelPackage(
        id: "6bit",
        pickerLabel: "SDXL 6-bit — iPhone",
        repoLabel: "stabilityai/stable-diffusion-xl-base-1.0, converted on Modal (6-bit)",
        variantLabel: "6-bit kmeans palettized TE + UNet chunks (SPLIT_EINSUM, chunked UNet, fp16-fix VAE in fp16)",
        zipBytes: 2_778_068_914,
        zipSHA256: "9a18b3d77c7d84ecef14c3d94508bd120689f1beec9b618924006b13531fcde0",
        zipURL: URL(string: "https://andre-pato--coreml-sdxl-fp16-serve-serve.us-east.modal.run/coreml-sdxl-6bit.zip")!,
        storagePrefix: "model-6bit",
        resourcesRootName: "coreml-sdxl-6bit",
        resourcesDirName: "coreml-sdxl-6bit_split_einsum",
        needsCompile: true,
        modelNames: xlModelNames,
        bakedSizeLabel: xlBakedSize,
        isXL: true,
        reduceMemoryDefault: true,
        disablesSafetyChecker: false)

    /// SD 1.5 for the 4 GB iPhone 13 (Build 5): Apple's own pre-converted
    /// iOS-targeted variant — 6-bit palettized, SPLIT_EINSUM_V2,
    /// pre-compiled .mlmodelc, "for iOS 17 or macOS 14" per the model
    /// card. Single TextEncoder, single non-chunked Unet, VAE encoder +
    /// decoder, baked 512x512. Zip inventory (verified 2026-12-12):
    /// TextEncoder 140,078,336 B (6-bit), Unet 648,213,202 B (6-bit),
    /// VAEDecoder 99,178,100 B (fp16), VAEEncoder 68,481,276 B,
    /// SafetyChecker 608,370,186 B (fp16; shipped but never loaded —
    /// see disablesSafetyChecker), vocab.json + merges.txt. The set
    /// the pipeline loads totals ~956 MB against the ~2.13 GB the app
    /// gets on the 13; the fp16 v1-5 set (~2.2 GB) would not fit.
    /// SD15-PIN
    static let sd15 = ModelPackage(
        id: "sd15",
        pickerLabel: "SD 1.5 — iPhone 13",
        repoLabel: "apple/coreml-stable-diffusion-v1-5-palettized",
        variantLabel: "split_einsum_v2_compiled (SPLIT_EINSUM_V2, 6-bit palettized, pre-compiled .mlmodelc, iOS 17+)",
        zipBytes: 1_565_721_769,
        zipSHA256: "49a6ac1f62e12a2b3e426730d686fa466e30cba11c03b85305775714fb9814ec",
        zipURL: URL(string: "https://huggingface.co/apple/coreml-stable-diffusion-v1-5-palettized/resolve/main/coreml-stable-diffusion-v1-5-palettized_split_einsum_v2_compiled.zip")!,
        storagePrefix: "model-sd15",
        resourcesRootName: "coreml-sd15-palettized",
        resourcesDirName: "coreml-stable-diffusion-v1-5-palettized_split_einsum_v2_compiled",
        needsCompile: false,
        modelNames: ["TextEncoder", "Unet", "VAEEncoder", "VAEDecoder"],
        bakedSizeLabel: "512x512 (latent 64x64, baked at conversion)",
        isXL: false,
        reduceMemoryDefault: true,
        disablesSafetyChecker: true)

    static func named(_ id: String) -> ModelPackage {
        switch id {
        case fp16.id: return fp16
        case sixBit.id: return sixBit
        case sd15.id: return sd15
        default: return apple
        }
    }
}

/// Phase 0/1 harness engine: downloads a pre-converted SDXL package
/// (Apple's palettized iOS package, or our own fp16 conversion from
/// Modal), compiles .mlpackage resources on-device when needed, runs
/// MLStableDiffusionPipeline (XL), and measures everything the spike
/// scope asks for: load/compile time, per-step time, decode time,
/// peak memory footprint, total time. All measurements are also written
/// to a shareable diagnostics log (Documents/harness-log.txt).
@MainActor
final class HarnessEngine: ObservableObject {

    static let computeUnitsLabel = "cpuAndNeuralEngine (VAE decoder is forced to cpuAndGPU by Apple's pipeline)"

    // MARK: - Package selection

    @Published var selectedPackageID: String
    var selectedPackage: ModelPackage { ModelPackage.named(selectedPackageID) }
    /// The picker is locked while anything is in flight for the current
    /// package (the DownloadManager serves one package at a time).
    var packageSwitchLocked: Bool {
        if isGenerating { return true }
        switch modelState {
        case .downloading, .verifying, .unzipping, .compiling: return true
        default: return DownloadManager.shared.isActive
        }
    }

    // MARK: - State

    enum ModelState: Equatable {
        case missing
        case downloading
        case verifying
        case unzipping
        case compiling(String)
        case ready
        case failed(String)
    }

    /// True when a complete assembled zip, verified (or size-matched and
    /// awaiting re-verification) against the package's pinned SHA-256,
    /// is on disk — an unzip failure then offers a retry that does NOT
    /// re-download (Build 5; André's iPhone 13 log showed a failed
    /// unzip discarding a byte-exact 2.78 GB zip).
    @Published var hasVerifiedZip: Bool = false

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

    /// Per-model on-device compile summary for the fp16 package
    /// (nil for Apple's pre-compiled package).
    private(set) var compileSummary: String?
    private var isCompiling = false

    private var logFileURL: URL

    static func mbText(_ bytes: Int64) -> String {
        let v = Double(bytes) / 1_000_000
        return v >= 100 ? String(format: "%.0f", v) : String(format: "%.1f", v)
    }
    var totalMBText: String { Self.mbText(selectedPackage.zipBytes) }
    var partialMBText: String { Self.mbText(partialBytes) }
    var resumedMBText: String { Self.mbText(resumedFromBytes) }

    // MARK: - Paths (per package)

    private var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    private func zipURL(for pkg: ModelPackage) -> URL {
        documentsURL.appendingPathComponent("model-\(pkg.id).zip")
    }
    private func resourcesBaseURL(for pkg: ModelPackage) -> URL {
        documentsURL.appendingPathComponent(pkg.resourcesRootName)
    }
    private func extractedURL(for pkg: ModelPackage) -> URL {
        resourcesBaseURL(for: pkg).appendingPathComponent(pkg.resourcesDirName)
    }
    private func compiledURL(for pkg: ModelPackage) -> URL {
        resourcesBaseURL(for: pkg).appendingPathComponent("compiled")
    }
    /// The directory handed to StableDiffusionPipeline: the extracted dir
    /// for Apple's pre-compiled package, the compiled dir for ours.
    private func activeResourcesURL(for pkg: ModelPackage) -> URL {
        pkg.needsCompile ? compiledURL(for: pkg) : extractedURL(for: pkg)
    }
    var logURL: URL { logFileURL }

    init() {
        selectedPackageID = UserDefaults.standard.string(forKey: "selectedPackageID") ?? ModelPackage.apple.id
        logFileURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("harness-log.txt")
        if let existing = try? String(contentsOf: logFileURL, encoding: .utf8) {
            logText = existing
        }
        applyReduceMemoryDefault(for: selectedPackage)
        wireDownloadManager()
        refreshModelState()
        log("=== CoreML Harness launch ===")
        log("device: \(Self.hardwareModel()) / \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        log("package [apple]: \(ModelPackage.apple.repoLabel) — \(ModelPackage.apple.variantLabel)")
        log("package [fp16]: \(ModelPackage.fp16.repoLabel) — \(ModelPackage.fp16.variantLabel)")
        log("package [6bit]: \(ModelPackage.sixBit.repoLabel) — \(ModelPackage.sixBit.variantLabel)")
        log("package [sd15]: \(ModelPackage.sd15.repoLabel) — \(ModelPackage.sd15.variantLabel)")
        log("selected package: \(selectedPackage.pickerLabel)")
        log("baked size: \(selectedPackage.bakedSizeLabel); compute units: \(Self.computeUnitsLabel)")
        let partial = DownloadManager.shared.partialBytes()
        partialBytes = partial
        if partial > 0 && modelState != .ready {
            log("partial download detected at launch: \(partial) of \(selectedPackage.zipBytes) bytes on disk — resume available")
        }
        DownloadManager.shared.reportCurrentState()
    }

    // MARK: - Package switching

    /// Package-driven default for the reduce-memory toggle: ON for the
    /// iPhone packages (6-bit SDXL for the 6 GB 12 Pro, SD 1.5 for the
    /// 4 GB 13), OFF for the iPad packages (the Phase 0/1 benchmark
    /// configuration). Applied when a package becomes active; the user
    /// can still flip the toggle afterwards, and the run header logs
    /// the state used.
    private func applyReduceMemoryDefault(for pkg: ModelPackage) {
        reduceMemory = pkg.reduceMemoryDefault
    }

    func selectPackage(_ id: String) {
        // The SwiftUI Picker binding may already have updated
        // selectedPackageID by the time this runs; the real "already
        // applied" test is whether the download manager is configured
        // for this package.
        let target = ModelPackage.named(id)
        if id == selectedPackageID,
           DownloadManager.shared.storagePrefix == target.storagePrefix { return }
        guard !packageSwitchLocked else {
            log("package switch to '\(id)' ignored: work in flight for '\(selectedPackageID)'")
            return
        }
        selectedPackageID = id
        UserDefaults.standard.set(id, forKey: "selectedPackageID")
        let pkg = selectedPackage
        applyReduceMemoryDefault(for: pkg)
        DownloadManager.shared.configure(url: pkg.zipURL, expectedBytes: pkg.zipBytes,
                                         storagePrefix: pkg.storagePrefix)
        partialBytes = DownloadManager.shared.partialBytes()
        resumedFromBytes = 0
        downloadFraction = pkg.zipBytes > 0 ? Double(partialBytes) / Double(pkg.zipBytes) : 0
        statusLine = ""
        compileSummary = nil
        hasVerifiedZip = false
        refreshModelState()
        log("selected package: \(pkg.pickerLabel) — \(pkg.variantLabel)")
        log("baked size: \(pkg.bakedSizeLabel)")
    }

    // MARK: - Download manager wiring (Build 2: background + resumable)

    private func wireDownloadManager() {
        let manager = DownloadManager.shared
        let pkg = selectedPackage
        manager.configure(url: pkg.zipURL, expectedBytes: pkg.zipBytes,
                          storagePrefix: pkg.storagePrefix)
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
                        if case .compiling = self.modelState { return }
                        if self.modelState == .verifying { return }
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
        let pkg = selectedPackage
        let zip = zipURL(for: pkg)
        do {
            let fm = FileManager.default
            if fm.fileExists(atPath: zip.path) { try fm.removeItem(at: zip) }
            try fm.moveItem(at: file, to: zip)
            let size = (try? fm.attributesOfItem(atPath: zip.path)[.size] as? NSNumber)?.int64Value ?? -1
            log("download complete: \(size) bytes on disk (expected \(pkg.zipBytes))")
            partialBytes = 0
            resumedFromBytes = 0
            hasVerifiedZip = false
            verifyZipThenUnzip()
        } catch {
            modelState = .failed("Saving download failed: \(error.localizedDescription)")
            log("download save FAILED: \(error.localizedDescription)")
        }
    }

    // MARK: - SHA-256 verification gate (Build 5)

    /// Streamed SHA-256 of a file (never loads it into memory — the
    /// fp16 zip is 6.9 GB).
    nonisolated static func sha256Hex(of file: URL) throws -> String {
        var hasher = SHA256()
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        while true {
            let block = try handle.read(upToCount: 1 << 20) ?? Data()
            if block.isEmpty { break }
            hasher.update(data: block)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Verify the assembled zip against the package's pinned SHA-256,
    /// then unzip. A hash MATCH proves the zip is good: it is kept on
    /// disk and an unzip failure offers a no-download retry. A
    /// MISMATCH means the bytes are wrong: discard and re-download.
    private func verifyZipThenUnzip() {
        let pkg = selectedPackage
        let zip = zipURL(for: pkg)
        modelState = .verifying
        statusLine = "Verifying download (SHA-256)…"
        log("verifying assembled zip against pinned SHA-256 \(pkg.zipSHA256)…")
        Task.detached(priority: .userInitiated) {
            do {
                let digest = try Self.sha256Hex(of: zip)
                await MainActor.run {
                    if digest == pkg.zipSHA256 {
                        self.log("zip SHA-256 verified: \(digest)")
                        self.hasVerifiedZip = true
                        self.unzipModel()
                    } else {
                        self.log("zip SHA-256 MISMATCH: got \(digest), expected \(pkg.zipSHA256) — discarding zip")
                        try? FileManager.default.removeItem(at: zip)
                        self.hasVerifiedZip = false
                        self.modelState = .failed("Downloaded zip failed SHA-256 verification — discarded. Please download again.")
                        self.statusLine = ""
                    }
                }
            } catch {
                await MainActor.run {
                    self.modelState = .failed("SHA-256 verification failed: \(error.localizedDescription)")
                    self.statusLine = ""
                    self.log("zip verify FAILED: \(error.localizedDescription)")
                }
            }
        }
    }

    /// Retry after an unzip failure (or from a relaunch that finds a
    /// complete zip on disk): re-verify the kept zip, then unzip —
    /// no re-download.
    func retryUnzip() {
        let pkg = selectedPackage
        let zip = zipURL(for: pkg)
        guard FileManager.default.fileExists(atPath: zip.path) else {
            hasVerifiedZip = false
            modelState = .missing
            return
        }
        log("retry unzip requested: re-verifying kept zip for package '\(pkg.id)' (no re-download)")
        verifyZipThenUnzip()
    }

    func refreshModelState() {
        if resourcesAreComplete() {
            modelState = .ready
            loadCompileSummaryIfPresent()
        } else {
            switch modelState {
            case .downloading, .verifying, .unzipping, .compiling: break
            default: modelState = .missing
            }
        }
        if modelState != .downloading {
            partialBytes = DownloadManager.shared.partialBytes()
        }
        // A complete assembled zip left on disk (e.g. an unzip failed
        // and the app was relaunched): it is size-matched here and
        // re-verified by retryUnzip() before use — offer the retry
        // instead of a fresh download.
        if modelState == .missing {
            let pkg = selectedPackage
            let zip = zipURL(for: pkg)
            let fm = FileManager.default
            if fm.fileExists(atPath: zip.path),
               let n = (try? fm.attributesOfItem(atPath: zip.path)[.size] as? NSNumber)?.int64Value,
               n == pkg.zipBytes {
                if !hasVerifiedZip {
                    log("complete zip on disk for package '\(pkg.id)' (\(n) bytes) — retry-unzip available without re-downloading")
                }
                hasVerifiedZip = true
            } else if hasVerifiedZip {
                hasVerifiedZip = false
            }
        }
        // The fp16 package is extracted but its compiled set is missing
        // or incomplete (e.g. the app was killed mid-compile): resume
        // compilation automatically — it is local, no network involved.
        if selectedPackage.needsCompile && modelState == .missing {
            ensureCompiledIfNeeded()
        }
    }

    /// The ACTIVE resources dir holds everything the pipeline loads:
    /// the package's model manifest as .mlmodelc + tokenizer files.
    private func resourcesAreComplete() -> Bool {
        let fm = FileManager.default
        let dir = activeResourcesURL(for: selectedPackage)
        let expected = selectedPackage.modelNames.map { "\($0).mlmodelc" } + ["vocab.json", "merges.txt"]
        return expected.allSatisfy { fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
    }

    /// The extracted (unzipped) set: .mlmodelc for Apple's packages,
    /// .mlpackage for ours.
    private func extractedAreComplete(for pkg: ModelPackage) -> Bool {
        let fm = FileManager.default
        let dir = extractedURL(for: pkg)
        let ext = pkg.needsCompile ? "mlpackage" : "mlmodelc"
        let expected = pkg.modelNames.map { "\($0).\(ext)" } + ["vocab.json", "merges.txt"]
        return expected.allSatisfy { fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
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
        let pkg = selectedPackage
        let already = DownloadManager.shared.partialBytes()
        resumedFromBytes = already
        partialBytes = already
        hasVerifiedZip = false
        modelState = .downloading
        downloadFraction = pkg.zipBytes > 0 ? Double(already) / Double(pkg.zipBytes) : 0
        statusLine = already > 0 ? "Resuming download…" : "Downloading model package…"
        log("download start requested: \(pkg.zipURL.absoluteString) (\(pkg.zipBytes) bytes); already on disk: \(already) bytes")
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
                    ContinuedDownload.submit(
                        expectedBytes: pkg.zipBytes,
                        subtitle: "CoreML Harness — \(pkg.pickerLabel) (\(pkg.sizeText))",
                        log: { [weak self] line in self?.log(line) })
                case .alreadyActive, .alreadyComplete:
                    break
                }
            }
        }
    }

    private func unzipModel() {
        let pkg = selectedPackage
        modelState = .unzipping
        statusLine = "Unzipping model package…"
        log("unzip start")
        let zip = zipURL(for: pkg)
        let dest = resourcesBaseURL(for: pkg)
        Task.detached(priority: .userInitiated) {
            do {
                let fm = FileManager.default
                if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
                try fm.createDirectory(at: dest, withIntermediateDirectories: true)
                try fm.unzipItem(at: zip, to: dest)
                try? fm.removeItem(at: zip)
                await MainActor.run {
                    self.hasVerifiedZip = false
                    if self.extractedAreComplete(for: pkg) {
                        self.log("unzip complete; resources verified at \(self.extractedURL(for: pkg).path)")
                        if pkg.needsCompile {
                            self.ensureCompiledIfNeeded()
                        } else {
                            self.modelState = .ready
                            self.statusLine = ""
                        }
                    } else {
                        self.modelState = .failed("Unzip finished but resources are incomplete")
                        self.log("unzip INCOMPLETE: expected files missing under \(dest.path)")
                    }
                }
            } catch {
                await MainActor.run {
                    // The zip passed SHA-256 verification before this
                    // attempt (or is size-matched awaiting it): it is
                    // KEPT — retryUnzip() re-verifies and retries
                    // without re-downloading (Build 5).
                    self.modelState = .failed("Unzip failed: \(error.localizedDescription)")
                    self.statusLine = ""
                    self.log("unzip FAILED: \(error.localizedDescription) — zip kept on disk for retry (no re-download needed)")
                }
            }
        }
    }

    func deleteModel() {
        let pkg = selectedPackage
        let fm = FileManager.default
        DownloadManager.shared.cancelAndDeleteAll()
        ContinuedDownload.finish(success: false)
        partialBytes = 0
        resumedFromBytes = 0
        hasVerifiedZip = false
        compileSummary = nil
        try? fm.removeItem(at: resourcesBaseURL(for: pkg))
        try? fm.removeItem(at: zipURL(for: pkg))
        generatedImage = nil
        refreshModelState()
        log("model deleted by user (package: \(pkg.pickerLabel))")
    }

    // MARK: - On-device .mlpackage compilation (fp16 package)

    private func loadCompileSummaryIfPresent() {
        guard selectedPackage.needsCompile, compileSummary == nil else { return }
        let url = compiledURL(for: selectedPackage).appendingPathComponent("compile-times.txt")
        if let text = try? String(contentsOf: url, encoding: .utf8), !text.isEmpty {
            compileSummary = text
        }
    }

    /// Compile each .mlpackage in the extracted set to a .mlmodelc in the
    /// compiled dir (MLModel.compileModel), once; results are cached on
    /// disk, so this runs only for a fresh download or an interrupted
    /// compile. Per-model times are logged and stored — they are part of
    /// the fp16 package's cold-load story.
    func ensureCompiledIfNeeded() {
        let pkg = selectedPackage
        guard pkg.needsCompile, !isCompiling else { return }
        guard extractedAreComplete(for: pkg) else { return }
        guard !resourcesAreComplete() else { return }
        isCompiling = true
        modelState = .compiling("starting…")
        statusLine = "Compiling models on-device…"
        log("on-device .mlpackage compilation started (one-time; results are cached)")
        let extracted = extractedURL(for: pkg)
        let compiled = compiledURL(for: pkg)
        Task.detached(priority: .userInitiated) {
            var lines: [String] = []
            let totalStart = Date()
            do {
                let fm = FileManager.default
                try fm.createDirectory(at: compiled, withIntermediateDirectories: true)
                for (i, name) in pkg.modelNames.enumerated() {
                    let dst = compiled.appendingPathComponent("\(name).mlmodelc")
                    if fm.fileExists(atPath: dst.path) {
                        lines.append("\(name): cached")
                        continue
                    }
                    await MainActor.run {
                        self.modelState = .compiling("\(name) (\(i + 1)/\(pkg.modelNames.count))")
                    }
                    let src = extracted.appendingPathComponent("\(name).mlpackage")
                    let t0 = Date()
                    let tmp = try await MLModel.compileModel(at: src)
                    if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
                    try fm.moveItem(at: tmp, to: dst)
                    lines.append(String(format: "%@: %.1f s", name, Date().timeIntervalSince(t0)))
                }
                for tf in ["vocab.json", "merges.txt"] {
                    let dst = compiled.appendingPathComponent(tf)
                    if !fm.fileExists(atPath: dst.path) {
                        try fm.copyItem(at: extracted.appendingPathComponent(tf), to: dst)
                    }
                }
                let total = Date().timeIntervalSince(totalStart)
                let summary = lines.joined(separator: "; ")
                    + String(format: "; TOTAL %.1f s", total)
                try? summary.write(to: compiled.appendingPathComponent("compile-times.txt"),
                                   atomically: true, encoding: .utf8)
                await MainActor.run {
                    self.isCompiling = false
                    self.compileSummary = summary
                    for line in lines { self.log("compile: \(line)") }
                    self.log(String(format: "on-device compilation TOTAL: %.1f s (cached in compiled/)", total))
                    if self.resourcesAreComplete() {
                        self.modelState = .ready
                        self.statusLine = ""
                        self.log("compiled resources verified at \(compiled.path)")
                    } else {
                        self.modelState = .failed("Compilation finished but compiled resources are incomplete")
                        self.log("compilation INCOMPLETE: expected files missing under \(compiled.path)")
                    }
                }
            } catch {
                await MainActor.run {
                    self.isCompiling = false
                    self.modelState = .failed("On-device compilation failed: \(error.localizedDescription)")
                    self.statusLine = ""
                    self.log("compilation FAILED: \(error.localizedDescription)")
                }
            }
        }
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

        let pkg = selectedPackage
        let resources = activeResourcesURL(for: pkg)
        let promptText = prompt
        let steps = stepCount
        let reduce = reduceMemory
        let seedValue = seed
        let guidance = guidanceScale
        let compileNote = compileSummary
        let runNumber = UserDefaults.standard.integer(forKey: "completedRuns") + 1
        let availAtStart = os_proc_available_memory()
        let footprintAtStart = Self.physFootprintBytes()

        log("--- run #\(runNumber) (\(runNumber == 1 ? "COLD: first load includes on-device Core ML compile" : "warm")) ---")
        log("package: \(pkg.pickerLabel) — \(pkg.variantLabel)")
        log("baked size: \(pkg.bakedSizeLabel)")
        log("pipeline: \(pkg.isXL ? "StableDiffusionXLPipeline" : "StableDiffusionPipeline (SD 1.x resources)")\(pkg.disablesSafetyChecker ? "; safety checker skipped at load (disableSafety: true)" : "")")
        if let compileNote {
            log("on-device .mlpackage compile (one-time, cached): \(compileNote)")
        }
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
            note("package: \(pkg.pickerLabel) — \(pkg.variantLabel)")

            let initStart = Date()
            do {
                let mlConfig = MLModelConfiguration()
                mlConfig.computeUnits = .cpuAndNeuralEngine
                // Both pipelines share PipelineConfiguration and the
                // StableDiffusionPipelineProtocol surface the
                // measurements use (loadResources / generateImages /
                // unloadResources), so the run code below is identical
                // for SDXL and SD 1.x. The 1.x pipeline (mlsd 1.1.0,
                // StableDiffusionPipeline+Resources) auto-detects a
                // chunked UNet if UnetChunk1/2 exist and otherwise
                // loads the single Unet.mlmodelc — SD 1.5 ships the
                // single form. Its SafetyChecker is skipped at load
                // for the sd15 package (disableSafety), matching the
                // SDXL packages, which ship no checker at all.
                let pipeline: StableDiffusionPipelineProtocol
                if pkg.isXL {
                    pipeline = try StableDiffusionXLPipeline(
                        resourcesAt: resources,
                        configuration: mlConfig,
                        reduceMemory: reduce)
                } else {
                    pipeline = try StableDiffusionPipeline(
                        resourcesAt: resources,
                        controlNet: [],
                        configuration: mlConfig,
                        disableSafety: pkg.disablesSafetyChecker,
                        reduceMemory: reduce)
                }
                let initSeconds = Date().timeIntervalSince(initStart)
                note(String(format: "pipeline init (tokenizer + model objects): %.2f s", initSeconds))

                let loadStart = Date()
                try pipeline.loadResources()
                let loadSeconds = Date().timeIntervalSince(loadStart)
                note(String(format: "loadResources (%@): %.2f s",
                            runNumber == 1 ? "cold, incl. compile" : "warm", loadSeconds))

                var config = PipelineConfiguration(prompt: promptText)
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
