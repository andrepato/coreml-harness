# CoreML Harness — RenderSpike Core ML Spike, Phase 0

Throwaway measurement harness. **Not** RenderSpike; a separate minimal app
whose only job is to answer the Phase 0 questions from
`~/workspace/renderspike/COREML-SPIKE-SCOPE.md`:

- Does Apple's `ml-stable-diffusion` Swift package (v1.1.0,
  `MLStableDiffusionPipeline`) build under the current Xcode/Swift and run
  on iPadOS 26+?
- How fast is Apple's **pre-converted stock SDXL iOS package**
  (`apple/coreml-stable-diffusion-xl-base-ios`,
  `split_einsum_compiled` — SPLIT_EINSUM attention, MBP ~4.04-bit UNet,
  fp16-fix VAE) on André's iPad Pro 11" M2 (16 GB)?
- Peak memory, cold (first-compile) vs warm load time, per-step time.

No model conversion happens anywhere in this project. The package is
downloaded by the app itself, exactly as Apple ships it (zip:
3,052,964,832 bytes), unzipped on device, and loaded from Documents.

## Package facts (verified from the download)

- Baked image size: **768×768** (latent 96×96) — sizes are fixed at
  conversion; the harness generates at the baked size only.
- Contents: TextEncoder.mlmodelc, TextEncoder2.mlmodelc,
  UnetChunk1.mlmodelc, UnetChunk2.mlmodelc, VAEDecoder.mlmodelc,
  vocab.json, merges.txt. No VAE encoder (txt2img only), no safety checker.
- Compute units: `cpuAndNeuralEngine` (Apple's prescribed config for the
  SPLIT_EINSUM iOS package; the pipeline internally forces the VAE
  decoder to cpuAndGPU).

## Fixed run configuration (for benchmark comparability)

Prompt "Swedish Girl" (editable), 20 steps (adjustable), seed 42,
guidance 7.0, scheduler DPM-Solver++ with Karras spacing, negative prompt
empty, `useDenoisedIntermediates` off. First run after model download is
labelled COLD (includes on-device Core ML compile); later runs WARM.

The harness reports, on screen and in a shareable diagnostics log
(Documents/harness-log.txt): pipeline init time, loadResources time,
step-0 time (incl. text encoding), per-step mean/median/min/max,
VAE decode time, total time, peak `phys_footprint`, and the generated
image (768×768), which can be saved to Photos.

## Build / ship

- `app/` — SwiftUI app (XcodeGen `project.yml`, deployment target iOS 17,
  iPad only, bundle `com.andrepato.coremlharness`). Dependencies:
  apple/ml-stable-diffusion 1.1.0, ZIPFoundation.
- CI (`.github/workflows/build-harness.yml`) builds the unsigned app on a
  GitHub-hosted macOS runner; the artifact is signed once locally with
  zsign + the "CoreML Harness App Store" profile and uploaded via
  `signing/upload_harness.py` (build 1).
- ASC: bundle ID `SSDQFJ84N4`, profile `ZBPR7JT28F` (created via API).
  The app record (SKU COREMLHARNESS) must be created in the App Store
  Connect web UI — the API cannot create app records (403).
