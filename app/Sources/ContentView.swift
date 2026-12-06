import SwiftUI

struct ContentView: View {
    @StateObject private var engine = HarnessEngine()

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Phase 0: Apple's pre-converted stock SDXL (iOS package) running through MLStableDiffusionPipeline — no conversion, exactly as Apple ships it.")
                            .font(.footnote)
                        Text("Package: \(HarnessEngine.packageRepo)")
                            .font(.footnote.monospaced())
                        Text("Variant: \(HarnessEngine.packageVariant)")
                            .font(.footnote.monospaced())
                        Text("Baked size: \(HarnessEngine.bakedSize)")
                            .font(.footnote.monospaced())
                        Text("Compute units: \(HarnessEngine.computeUnitsLabel)")
                            .font(.footnote.monospaced())
                    }
                } header: {
                    Text("Core ML Spike — Phase 0")
                }

                Section {
                    switch engine.modelState {
                    case .missing:
                        if engine.partialBytes > 0 {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("Partial download on disk: \(engine.partialMBText) of \(engine.totalMBText) MB")
                                    .font(.footnote.monospaced())
                                Button("Resume download") { engine.downloadModel() }
                            }
                        } else {
                            Button("Download model package (3.05 GB)") { engine.downloadModel() }
                        }
                    case .downloading:
                        VStack(alignment: .leading, spacing: 6) {
                            if engine.resumedFromBytes > 0 {
                                Text("Resuming — \(engine.resumedMBText) of \(engine.totalMBText) MB already downloaded")
                                    .font(.footnote.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            ProgressView(value: engine.downloadFraction)
                            Text(String(format: "Downloading… %.1f%% at %.1f MB/s",
                                        engine.downloadFraction * 100, engine.downloadMBps))
                                .font(.footnote.monospaced())
                        }
                    case .unzipping:
                        HStack { ProgressView(); Text("Unzipping…").font(.footnote) }
                    case .ready:
                        HStack {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                            Text("Model ready").font(.footnote)
                            Spacer()
                            Button("Delete", role: .destructive) { engine.deleteModel() }
                                .font(.footnote)
                        }
                    case .failed(let message):
                        VStack(alignment: .leading, spacing: 6) {
                            Text(message).font(.footnote).foregroundStyle(.red)
                            if engine.partialBytes > 0 {
                                Text("Progress kept: \(engine.partialMBText) of \(engine.totalMBText) MB downloaded — resuming continues from there.")
                                    .font(.footnote.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Button(engine.partialBytes > 0 ? "Resume download" : "Retry download") { engine.downloadModel() }
                        }
                    }
                    if !engine.statusLine.isEmpty && engine.modelState != .downloading {
                        Text(engine.statusLine).font(.footnote).foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Model")
                }

                Section {
                    TextField("Prompt", text: $engine.prompt, axis: .vertical)
                        .lineLimit(2...4)
                    Stepper("Steps: \(engine.stepCount)", value: $engine.stepCount, in: 1...50)
                    HStack {
                        Text("Seed")
                        Spacer()
                        Text("\(engine.seed) (fixed)").foregroundStyle(.secondary)
                    }
                    HStack {
                        Text("Guidance")
                        Spacer()
                        Text(String(format: "%.1f (fixed)", engine.guidanceScale)).foregroundStyle(.secondary)
                    }
                    Toggle("Reduce memory (stage-by-stage loading)", isOn: $engine.reduceMemory)
                    Button(engine.isGenerating ? "Generating…" : "Generate") { engine.generate() }
                        .disabled(engine.modelState != .ready || engine.isGenerating)
                    if engine.isGenerating {
                        VStack(alignment: .leading, spacing: 6) {
                            ProgressView(value: Double(engine.currentStep), total: Double(max(engine.totalSteps, 1)))
                            Text(String(format: "Step %d/%d • elapsed %.1fs • last step %.2fs",
                                        engine.currentStep, engine.totalSteps,
                                        engine.elapsed, engine.lastStepSeconds))
                                .font(.footnote.monospaced())
                        }
                    }
                } header: {
                    Text("Generate (768×768, baked size)")
                }

                if let image = engine.generatedImage {
                    Section {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                        Button("Save sample to Photos") { engine.saveToPhotos() }
                    } header: {
                        Text("Result")
                    }
                }

                Section {
                    Text(engine.report)
                        .font(.footnote.monospaced())
                        .textSelection(.enabled)
                } header: {
                    Text("Measurements")
                }

                Section {
                    ScrollView {
                        Text(engine.logText)
                            .font(.caption2.monospaced())
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    .frame(maxHeight: 220)
                    ShareLink(item: engine.logURL) {
                        Label("Share diagnostics log", systemImage: "square.and.arrow.up")
                    }
                } header: {
                    Text("Diagnostics")
                }
            }
            .navigationTitle("CoreML Harness")
        }
    }
}
