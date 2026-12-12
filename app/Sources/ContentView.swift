import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var engine = HarnessEngine()
    @State private var showingLogShare = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    introCard
                    modelCard
                    settingsCard
                    generateCard
                    if let image = engine.generatedImage {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                        Button("Save sample to Photos") { engine.saveToPhotos() }
                            .buttonStyle(.bordered)
                    }
                    reportCard
                    logCard
                }
                .padding()
            }
            .navigationTitle("CoreML Harness")
            .onAppear { engine.refreshModelState() }
            .onChange(of: engine.selectedPackageID) { _, newValue in
                // The picker binding updates selectedPackageID first;
                // selectPackage applies the switch (download manager,
                // on-disk state) unless it was already applied.
                engine.selectPackage(newValue)
            }
            .sheet(isPresented: $showingLogShare) {
                ShareSheet(items: [engine.logURL])
            }
        }
    }

    private var introCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Phase 0 + 1 + iPhone: Core ML diffusion on the Neural Engine")
                .font(.headline)
            Text("Same stock SDXL base, three packages. Phase 0 proved Apple's pre-converted iOS package (MBP ~4-bit palettized) runs fast (1.56 s/step) but produces a smeared image. Phase 1 asks: does the SAME model at fp16 — converted by us on Modal, no palettization — produce a CORRECT image through the same pipeline? The 6-bit package is the iPhone recipe: same conversion, palettized to 6 bits so it can fit a 6 GB iPhone 12 Pro (reduce-memory defaults ON for it). Build 5 adds SD 1.5 for the 4 GB iPhone 13: SDXL is killed by the OS during model load there, so Apple's pre-converted 6-bit palettized SD 1.5 (the tier that fits a 4 GB phone; reduce-memory defaults ON) is the fourth package.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            Text("Baked size: \(engine.selectedPackage.bakedSizeLabel). Benchmark: \"Swedish Girl\", 20 steps, seed 42, guidance 7.0, DPM-Solver++ Karras.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var modelCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Model package").font(.headline)
            Picker("Package", selection: $engine.selectedPackageID) {
                Text(ModelPackage.apple.pickerLabel).tag(ModelPackage.apple.id)
                Text(ModelPackage.fp16.pickerLabel).tag(ModelPackage.fp16.id)
                Text(ModelPackage.sixBit.pickerLabel).tag(ModelPackage.sixBit.id)
                Text(ModelPackage.sd15.pickerLabel).tag(ModelPackage.sd15.id)
            }
            .pickerStyle(.menu)
            .disabled(engine.packageSwitchLocked)
            Text(engine.selectedPackage.repoLabel)
                .font(.footnote)
                .foregroundStyle(.secondary)
            Text(engine.selectedPackage.variantLabel)
                .font(.footnote)
                .foregroundStyle(.secondary)
            switch engine.modelState {
            case .missing:
                if engine.hasVerifiedZip {
                    Text("A complete downloaded zip is on disk for this package — retry the unzip instead of downloading again.")
                        .font(.footnote)
                        .foregroundStyle(.orange)
                    Button("Retry unzip (no re-download)") { engine.retryUnzip() }
                        .buttonStyle(.borderedProminent)
                    Button("Download package (\(engine.selectedPackage.sizeText))") { engine.downloadModel() }
                        .buttonStyle(.bordered)
                } else if engine.partialBytes > 0 {
                    Text("Partial download on disk: \(engine.partialMBText) MB of \(engine.totalMBText) MB — tap Resume to continue from there.")
                        .font(.footnote)
                        .foregroundStyle(.orange)
                    Button("Resume download (\(engine.selectedPackage.sizeText))") { engine.downloadModel() }
                        .buttonStyle(.borderedProminent)
                } else {
                    Button("Download package (\(engine.selectedPackage.sizeText))") { engine.downloadModel() }
                        .buttonStyle(.borderedProminent)
                }
            case .downloading:
                ProgressView(value: engine.downloadFraction)
                Text(downloadProgressText)
                    .font(.footnote)
                    .monospacedDigit()
                Text("The download runs in a background session: it continues if you leave the app, and if the app is killed it restarts from the bytes already on disk. A system progress popup (BGContinuedProcessingTask) also tracks it.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            case .verifying:
                ProgressView()
                Text("Verifying download (SHA-256)…").font(.footnote)
            case .unzipping:
                ProgressView()
                Text("Unzipping…").font(.footnote)
            case .compiling(let what):
                ProgressView()
                Text("Compiling \(what) on-device — one-time, results are cached. Our packages ship .mlpackage files; the pipeline needs compiled .mlmodelc.")
                    .font(.footnote)
            case .ready:
                Label("Model ready", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                if let summary = engine.compileSummary {
                    Text("On-device compile (one-time): \(summary)")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Button("Delete model", role: .destructive) { engine.deleteModel() }
                    .font(.footnote)
            case .failed(let message):
                Text(message).font(.footnote).foregroundStyle(.red)
                if engine.hasVerifiedZip {
                    Text("The downloaded zip is verified/complete and kept on disk — retry the unzip, no re-download needed.")
                        .font(.footnote)
                        .foregroundStyle(.orange)
                    Button("Retry unzip (no re-download)") { engine.retryUnzip() }
                        .buttonStyle(.borderedProminent)
                    Button("Re-download instead") { engine.downloadModel() }
                        .buttonStyle(.bordered)
                } else {
                    if engine.partialBytes > 0 {
                        Text("Partial download kept: \(engine.partialMBText) MB of \(engine.totalMBText) MB on disk.")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    }
                    Button(engine.partialBytes > 0 ? "Resume download" : "Retry download") { engine.downloadModel() }
                        .buttonStyle(.borderedProminent)
                }
                Button("Delete model", role: .destructive) { engine.deleteModel() }
                    .font(.footnote)
            }
            if !engine.statusLine.isEmpty && engine.modelState != .downloading {
                Text(engine.statusLine).font(.footnote).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var downloadProgressText: String {
        var text = "Downloading… \(Int(engine.downloadFraction * 100))%  •  \(engine.partialMBText) MB of \(engine.totalMBText) MB"
        if engine.resumedFromBytes > 0 {
            text += "  •  resumed from \(engine.resumedMBText) MB"
        }
        if engine.downloadMBps > 0.05 {
            text += String(format: "  •  %.2f MB/s", engine.downloadMBps)
        }
        return text
    }

    private var settingsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Generation").font(.headline)
            TextField("Prompt", text: $engine.prompt)
                .textFieldStyle(.roundedBorder)
                .disabled(engine.isGenerating)
            Stepper("Steps: \(engine.stepCount)", value: $engine.stepCount, in: 1...50)
                .disabled(engine.isGenerating)
            Toggle("Reduce memory (pipeline flag)", isOn: $engine.reduceMemory)
                .disabled(engine.isGenerating)
            Text("Seed 42 • guidance 7.0 • DPM-Solver++ Karras • compute units: CPU + Neural Engine")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var generateCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button(engine.isGenerating ? "Generating…" : "Generate") {
                engine.generate()
            }
            .buttonStyle(.borderedProminent)
            .disabled(engine.modelState != .ready || engine.isGenerating)
            if engine.isGenerating {
                ProgressView(value: Double(engine.currentStep), total: Double(max(engine.totalSteps, 1)))
                Text("Step \(engine.currentStep)/\(engine.totalSteps) • elapsed \(String(format: "%.1f", engine.elapsed))s • last step \(String(format: "%.2f", engine.lastStepSeconds))s")
                    .font(.footnote)
                    .monospacedDigit()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var reportCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Measurements").font(.headline)
            Text(engine.report)
                .font(.system(.footnote, design: .monospaced))
                .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var logCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Diagnostics log").font(.headline)
                Spacer()
                Button("Share log") { showingLogShare = true }
                    .font(.footnote)
            }
            ScrollView {
                Text(engine.logText.isEmpty ? "(empty)" : engine.logText)
                    .font(.system(size: 10, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .frame(height: 220)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
