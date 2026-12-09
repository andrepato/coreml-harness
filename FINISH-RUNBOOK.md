# CoreML Harness — Finish Runbook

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
