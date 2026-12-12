# CoreML Harness — Finish Runbook

## BUILD 5 ADDENDUM (2026-12-12) — SD 1.5 package for the 4 GB iPhone 13

Build 5 (CFBundleVersion 5, commit db7b10a, CI 48966495332 green, ASC
build e5495bed VALID, Internal Testers, André INSTALLED) adds the
fourth package: 'SD 1.5 — iPhone 13'. André's iPhone 13 (iPhone14,5)
jetsam-killed every SDXL generation during pipeline load (app gets
~2.13 GB there); SD 1.5 is the tier that fits.

Package (verified from primary sources + the downloaded zip):
apple/coreml-stable-diffusion-v1-5-palettized, file
coreml-stable-diffusion-v1-5-palettized_split_einsum_v2_compiled.zip,
1,565,721,769 B, sha256
49a6ac1f62e12a2b3e426730d686fa466e30cba11c03b85305775714fb9814ec.
Apple's card: 6-bit palettized weights "for iOS 17 or macOS 14",
SPLIT_EINSUM_V2, pre-compiled .mlmodelc (needsCompile=false). The
main v1-5 repo ships NO zip (folders only) and its fp16 set (~2.2 GB)
would not fit the 13 — the palettized zip is the right variant.
Inventory inside the single top folder: TextEncoder 140,078,336 B
(6-bit), Unet 648,213,202 B (6-bit, single non-chunked), VAEDecoder
99,178,100 B (fp16), VAEEncoder 68,481,276 B, SafetyChecker
608,370,186 B (fp16, shipped but never loaded), vocab/merges.
Pipeline-loaded set ≈ 956 MB; baked 512x512 (latent 64x64).

Harness changes:
- ModelPackage is now fully per-package: modelNames manifest,
  bakedSizeLabel (launch + run-header logs read it from the package),
  isXL, reduceMemoryDefault (replaces the 6-bit special case; ON for
  6-bit + SD 1.5), disablesSafetyChecker, zipSHA256 (all four pinned;
  Apple's XL hash computed from the Phase 0 zip on disk).
- Generation runs through StableDiffusionPipelineProtocol: XL via
  StableDiffusionXLPipeline, 1.x via StableDiffusionPipeline
  (resourcesAt:controlNet:configuration:disableSafety:reduceMemory:).
  mlsd 1.1.0's 1.x resource loader auto-detects chunked vs single
  UNet and loads SafetyChecker/VAEEncoder only if present; for SD 1.5
  the harness passes disableSafety: true so the 608 MB checker is
  never loaded (the SDXL packages ship none — same semantics).
  PipelineConfiguration is shared by both pipelines, so the benchmark
  config + Measurements format are byte-identical.
- SHA-256 VERIFY GATE (from André's iPhone 13 log: a failed unzip
  discarded a byte-exact 2.78 GB zip and forced a full re-download):
  handleDownloadedFile now verifies the assembled zip (streamed
  CryptoKit SHA-256, new .verifying state) before unzipping. Match →
  zip kept; unzip failure keeps it too and the UI offers "Retry
  unzip (no re-download)" (retryUnzip re-verifies, then unzips).
  Mismatch → zip discarded, re-download. refreshModelState also
  offers the retry when a size-matched zip is found on disk at
  launch. Picker switched segmented → menu (4 packages).
- DownloadManager.initialStoragePrefix now maps the persisted
  selection through ModelPackage (was fp16/apple only).

Ship chain as before: sign ONCE in fresh dir build/t5 (in place, no
-o), verify_seal.py SEAL VALID (also re-verified from the IPA
extraction), upload COMPLETE with zero errors/warnings, poll VALID,
finalize: encryption already false (PATCH 409 = already set),
Internal Testers assigned, André INSTALLED.

---

## BUILD 4 ADDENDUM (2026-12-11/12) — universal app + SDXL 6-bit iPhone package

Build 4 (CFBundleVersion 4, commits 6236216 + e899d1c, CI 48902594279
green, ASC build VALID, Internal Testers, André INSTALLED) makes the
harness UNIVERSAL (TARGETED_DEVICE_FAMILY "1,2") so it reaches André's
iPhone 12 Pro, and adds the third package: 'SDXL 6-bit — iPhone'.

The 6-bit package (~/workspace/coreml-phase1/convert6.py, Modal app
coreml-sdxl-6bit, STOPPED after the run): same conversion as Phase 1
EXCEPT 6-bit kmeans palettization. Two conversion facts worth keeping:
(1) mlsd 1.1.0's `--quantize-nbits` does NOT palettize chunked UNet
outputs — quantize_weights() only touches packages named
text_encoder/text_encoder_2/unet, so with --chunk-unet it would
palettize only the unshipped monolith. convert6.py therefore applies
mlsd's exact OpPalettizerConfig (kmeans, nbits=6, gather excluded) as a
post-step to the shipped packages: TextEncoder, TextEncoder2,
UnetChunk1, UnetChunk2. The VAE decoder is never palettized by mlsd
and stays fp16. (2) Palettization is SLOW: function wall 4,686.6 s
(peak RAM 22.25 GiB); the two UNet chunks took ~50 min each.
Result: TextEncoder 140,042,903 B; TextEncoder2 601,052,453 B;
UnetChunk1 972,150,866 B; UnetChunk2 964,077,751 B; VAEDecoder
99,156,346 B (all spec v7, weights present); zip 2,778,068,914 B,
sha256 9a18b3d77c7d84ecef14c3d94508bd120689f1beec9b618924006b13531fcde0.
Served by the SAME Modal serve app (coreml-sdxl-fp16-serve) at
/coreml-sdxl-6bit.zip — both routes re-verified HTTP 206 after the
redeploy; STOP the serve app only after André has downloaded BOTH zips.
In the harness, the 6-bit package defaults reduceMemory ON when active
(the toggle stays adjustable; the run header logs the state used).

Ship-chain lessons from this build:
- CI caught a real Swift error in the first attempt (run 48902296549):
  calling a method in init() before all stored properties are
  initialized. Fixed by moving the call after logFileURL assignment.
- ZSIGN OUTPUT TRAP: `zsign -o <name>.app` is pathological — it wrote
  a 21 GB runaway file (killed + deleted). ALWAYS sign in place (no
  -o) and zip the Payload yourself, as in the Build 3 addendum.
- The seal check is now a saved script: signing/verify_seal.py
  (special slots -1/-3/-5/-7, all code pages, CodeResources hashes).
  One subtlety it encodes: the final code page is hashed only up to
  codeLimit (bytes beyond are the signature blob) — hashing the full
  file page falsely reports a broken seal.
- Modal client from this VM needs python-socks installed in the venv
  (egress proxy): pip install 'python-socks[asyncio]' into
  ~/workspace/coreml-phase1/.venv, else "Could not connect to the
  Modal server."

---

## BUILD 3 ADDENDUM (2026-12-08) — Phase 1 fp16 package + a zsign seal trap

Build 3 (CFBundleVersion 3, commit a4c444e, CI 48190188180 green,
ASC build VALID, Internal Testers, André INSTALLED) adds the Phase 1
package picker: 'Apple iOS (4-bit)' vs 'Ours fp16 (Modal)' — stock SDXL
converted on Modal (ml-stable-diffusion 1.1.0, fp16, SPLIT_EINSUM,
chunked UNet, latent 96x96, fp16-fix VAE, NO quantization; zip
6,880,984,495 B, sha256 f0ad8d2a…d7616), served with HTTP Range from a
Modal web function (`coreml-sdxl-fp16-serve`, STOP IT after André's
download completes). The fp16 zip ships .mlpackage files; the harness
compiles them to .mlmodelc on-device (MLModel.compileModel, one-time,
cached, per-model times logged). Conversion details + workarounds:
~/workspace/coreml-phase1/ (convert.py header + patch_chunk.py).

**ZSIGN TRAP (cost one rejected upload, error 90034):** the first
Build 3 IPA, signed exactly per the chain below into signing/stage1,
came back 90034 "not signed using an Apple submission certificate".
Root cause found by parsing the CodeDirectory: special slot -1 did NOT
equal sha256(Info.plist) — a broken seal, produced by zsign in that
directory/run (mechanism unproven; a repeat signing in a fresh
directory, build/t1, produced a perfect seal). LESSON: after signing,
ALWAYS verify the seal before uploading — check CodeDirectory special
slots (-1 Info.plist, -3 CodeResources, -5/-7 entitlements) and the
CodeResources file hashes against the signed app (a ~40-line Python
Mach-O parse; b2/b3 examples were verified this way). If the seal is
bad, re-sign ONCE from the unsigned artifact in a FRESH directory and,
if zsign's own archiving misbehaves, zip the Payload/ yourself — the
signed .app directory is the deliverable, the IPA is just its zip.
The good Build 3 IPA was produced exactly that way (signed once in
build/t1, zipped with `zip -qr -X`, re-verified from the extraction).

---

## BUILD 2 ADDENDUM (2026-12-06) — resumable background download

André's report after three failed 3.05 GB attempts: Build 1's download was
a foreground URLSession (`URLSessionConfiguration.default` in the old
`downloadModel()`), a fresh task per attempt, no resume data ever read,
no partial bytes persisted — every interruption restarted from byte 0.

Build 2 (CFBundleVersion 2, upload_harness.py BUILD = "2", IPA
CoreMLHarness-2.ipa) replaces it with `DownloadManager`:
- Background URLSession (id `com.andrepato.coremlharness.modeldownload`),
  32 MiB Range chunks; completed chunks append to
  `Documents/model.zip.partial` (never deleted by failures); chunk state
  in `model-download-state.json`; persisted task resume data in
  `model-chunk.resumeData` is tried first on a new attempt, Range from the
  partial's byte count is the fallback; a 200 answer to a Range request
  restarts the attempt cleanly. HF Range verified live (206, 2026-12-06).
- BGContinuedProcessingTask (iOS 26, wildcard id
  `com.andrepato.coremlharness.download.*` in
  BGTaskSchedulerPermittedIdentifiers + UIBackgroundModes [processing])
  shows the system progress popup; progress mirrors real bytes including
  resumed ones. AppDelegate wires handleEventsForBackgroundURLSession.
- Ship chain identical to Build 1 (CI → artifact → sign ONCE with
  ZBPR7JT28F → upload/poll/finalize), with BUILD bumped to "2" in
  upload_harness.py and project.yml.

---


State at handover (2026-12-05 ~22:30 CET): everything that can be done
without a browser is DONE. Two web-UI items remain — the same two as the
RenderSpike chain (BUILD-LOG "FINISH RUNBOOK"). After they land, the
local steps below finish the ship mechanically.

## DONE + VERIFIED

- Harness app source written and pushed: `andrepato/coreml-harness`
  (public) @ eaba202 — SwiftUI app (iOS 17, iPad-only), XcodeGen
  project, deps apple/ml-stable-diffusion 1.1.0 + ZIPFoundation.
- ASC bundle ID CREATED via API: com.andrepato.coremlharness,
  resource SSDQFJ84N4, seed S653V383ND.
- Profile CREATED + saved: "CoreML Harness App Store" id ZBPR7JT28F,
  UUID c8d863ab-0e90-4927-b751-4523eb281689, ACTIVE, expires 2027-10-10,
  at signing/CoreML_Harness_App_Store.mobileprovision. Entitlements
  verified by plist parse (no increased-memory-limit — that capability
  is portal-only; see optional item C).
- Distribution cert Y83RX555U4 "Apple Distribution: André Oliveira"
  (key ~/workspace/expo-tunnel/ios-certs/davinci_distribution.key,
  cert ~/workspace/user/files/distribution.cer).
- Package identity verified from primary sources (HF API + Unet
  metadata.json): apple/coreml-stable-diffusion-xl-base-ios,
  split_einsum_compiled zip = 3,052,964,832 B, latent 96×96 → baked
  768×768, mixed-precision palettized weights, chunked UNet.
- ASC creds: ASC_KEY_ID=444A9V364M,
  ASC_ISSUER_ID=40ad788d-e351-4478-b2d2-c093b39930cc,
  ASC_P8_PATH=~/workspace/expo-tunnel/ios-certs/family-events/AuthKey_444A9V364M.p8
  (helper smoke: certs/bundle 200).

## WEB-UI ITEMS (browser only — token scope wall re-verified this run)

A. GitHub: create file `.github/workflows/build-harness.yml` in
   andrepato/coreml-harness with the content of
   ~/workspace/coreml-harness/ci/build-harness.yml (identical copy;
   git push of the file is refused: OAuth token lacks `workflow`
   scope — re-verified 2026-12-05). Creating it on main triggers the
   build (workflow_dispatch also enabled). Artifact:
   "CoreMLHarness-app-unsigned" (CoreMLHarness.app), retention 30 d.
B. App Store Connect: create the app record — New App, platform iOS,
   name "CoreML Harness", primary language English (U.S.), bundle ID
   com.andrepato.coremlharness, SKU **COREMLHARNESS**. (API returns
   403 for app creation; upload_harness.py refuses without the record
   and prints this same instruction.)
C. OPTIONAL (portal): enable "Increased Memory Limit" on App ID
   com.andrepato.coremlharness (SSDQFJ84N4), then the profile must be
   regenerated (delete ZBPR7JT28F, re-run create-profile + save-profile
   in signing/asc_harness.py). Only needed if Phase 0 wants the
   entitlement in the measurement; Apple's own iPad benchmark ran this
   package without reduceMemory on a 16 GB iPad, and the harness
   measures phys_footprint either way.

## LOCAL FINISH (after A + B)

From ~/workspace/coreml-harness with the ASC env above exported:

1. `gh run download -R andrepato/coreml-harness -n CoreMLHarness-app-unsigned -D build/artifact`
   → build/artifact/CoreMLHarness.app (unsigned, Assets.car compiled
   by actool on the runner, DT keys stamped by xcodebuild).
   Sanity: check the binary for the harness strings
   ("CoreML Harness", "MLStableDiffusionPipeline") and that
   Assets.car exists in the .app.
2. Stage + sign ONCE (never re-sign):
   `mkdir -p signing/stage1/Payload && cp -R build/artifact/CoreMLHarness.app signing/stage1/Payload/`
   `rm -rf ~/.zsign_cache`
   `~/workspace/zsign/zsign -k ~/workspace/expo-tunnel/ios-certs/davinci_distribution.key -c ~/workspace/user/files/distribution.cer -m signing/CoreML_Harness_App_Store.mobileprovision -o signing/CoreMLHarness-1.ipa signing/stage1/Payload/CoreMLHarness.app`
   (zsign can emit the IPA directly with -o; or zip the Payload dir.)
   Verify in the IPA: bundle id com.andrepato.coremlharness,
   CFBundleVersion 1, arm64, Assets.car present.
3. `cd signing && python3 upload_harness.py upload ./CoreMLHarness-1.ipa`
4. `python3 upload_harness.py poll` — REAL verdict; expect VALID
   (watch for 90022/90023/90713 icon class, 90507 DT keys, 90034
   re-sign — none expected on this route).
5. `python3 upload_harness.py finalize <build-id>` — sets
   usesNonExemptEncryption=false, assigns Internal Testers, verifies
   André's tester record (andre.pato@gmail.com) and prints the
   API-verified end state.

## ANDRÉ'S RUN (after finalize)

1. TestFlight → CoreML Harness → Install, open it.
2. Tap "Download model package (3.05 GB)" (Wi-Fi; HF direct). Wait for
   "Model ready".
3. Prompt is prefilled "Swedish Girl", steps 20, seed 42, guidance 7.0,
   DPM-Solver++ Karras, reduce-memory OFF (Apple's benchmark config).
   Tap Generate. First run is COLD (includes on-device compile) —
   expect it to be slow to start; watch step times settle.
4. Read the Measurements section (or share the diagnostics log back):
   loadResources time, per-step mean/median, decode time, total,
   peak footprint, image shown on screen; "Save sample to Photos"
   keeps the picture.
5. Optional second run (WARM) for the warm-load comparison, and an
   optional third run with "Reduce memory" ON if footprint is a
   concern.
