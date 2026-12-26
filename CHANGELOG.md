# Changelog

## 0.8.1 — 2026-12-26

- Supersede the unpublished 0.8.0 build. Link the macOS compiler runtime required by ONNX Runtime CoreML objects.

- Synthesize planned narration units, reuse cached readback audio and keep reference identities stable across repeated cloning requests.
- Share one ONNX Runtime environment across sessions and unify PCM resampling for transcription and voice references. Update Candle to 0.11.1 and ONNX Runtime to 1.31.0.
- **Breaking for SDK users:** Rust 1.99 is now required. Text processing uses v4 identities. Regenerate affected caches and revalidate voice quality before reusing prior rankings.

## 0.7.1 — 2026-12-26

- Supersede the unpublished 0.7.0 tag. Fix the parallel download test fixture and run native builds alongside validation, reusing trusted main-branch dependency caches.

- Reuse local transcription and speaker embedding sessions, expose style limits and freeze resource plans before downloading.
- Preview and confirm removal of one model or its interrupted downloads. Keep shared dependencies and recheck the cache before unlinking files. Hosts must exclude active work and warn users about other Hub clients.

- Coalesce download callback progress in a latest-value watch slot instead of dropping full-queue notifications. Forwarding belongs to the download future and flushes exact completion or last real bytes before return; disconnected progress consumers do not cancel the download.

- **Breaking:** replace single-voice bundles with current-format multi-voice packages and the model-free `VoiceLibrary` inspect/plan/import/export API. Old transfer methods and CLI `import-bundle` are removed; `voices import-packages` accepts multiple files and `voices export` accepts multiple IDs. The current asset root is `voices-v3`. Only v3 records and packages are accepted. A recording keeps the same fingerprint across description changes and exports. Historical data stays untouched. Typed failures, bounded validation, immutable previews, explicit conflict decisions, per-item reports and cooperative cancellation replace string-based transfer orchestration.

- Load model files directly from the shared Hugging Face cache. Manifests pin the repository, commit, filename, size and SHA-256. Inventory and preparation check the same files without building a separate model directory.
- Pin Kokoro, CosyVoice3 and IndexTTS to the [reorganized runtime repository](docs/records/resources/hf-reorganization-2026-12-19.md). The model bytes and logical inputs are unchanged. WeText graphs are shared.
- Configure resumable transfers with `Registry::with_download_options`. The default transport prefers Xet when available and can fall back to HTTP. Hosts manage cancellation and restart.
- `ModelAdapter::prepare`, reference install and design-engine construction receive the registry's `Downloads`. `VoiceStudio::at_registry` shares the host registry's download settings. The event protocol stays at v7.

## 0.6.1 — 2026-10-27

- Require successful CPU CI, platform contracts, artifact builds and archive smoke before hosting a release; skipped jobs cannot publish an empty release. Regenerate the pinned cargo-dist workflow through the checked repository script.
- Isolate invalid UTF-8/missing-file CLI tests from the user configuration, including CLI builds without a model backend. Runtime synthesis is unchanged.
- Publish the application and facade patch; reuse the libraries published in the 0.6.0 batch. The incomplete application 0.6.0 release remains a draft and its tag is preserved.

## 0.6.0 — 2026-10-27

- Include Kokoro v1.1-zh and optional g2pW pronunciation in standard CPU distributions, with decoder Metal offload on macOS. Official converted resources remain explicit; no weights are bundled or silently downloaded.
- Optimize Kokoro CPU window buffers, normalization and vector Snake operations while preserving complete PCM in the recorded validation corpus. Same-machine eight-thread comparisons and memory evidence are linked from docs/kokoro.md.
- Publish talechime-kokoro 0.1.0 and refresh the Rust dependency graph. Facade/core are 0.6.0, backends/protocol 0.4.0 and MOSS/VoxCPM 0.2.0 for removed public APIs; protocol wire version remains v7.
- Add model discovery and model-independent VoiceStudio. Hosts must update removed rolling/dual-reference fields and APIs; only current data formats are supported.
- Retire MOSS Local 1.7B, Nano ONNX, the old nano model ID and DirectML paths. MOSS supports nano-candle and realtime-1.7b; unsupported legacy selections fail without migration or overwrite.

- Use official fixed-reference or preset synthesis for every backend. Remove host rolling PCM, dual-reference and reference-anchor experiments, related CLI/wire/API fields, and old comparison runners. Chapter caches use a new fixed-reference policy key; existing voice assets remain untouched.

- Unify backend registration and model preparation around resolved model identities, with adapter-owned resources, devices and recovery. CLI and library use the same preparation service.
- Move audio output behind the facade playback feature and downloads into backend resources; remove audio-output and HTTP dependencies from core.
- Make segmentation requests explicit and duration learning execution-local. Remove the selected-voice state and the separate whole-text segmentation API.
- Remove legacy directory/data migration and configuration-driven session APIs. Current plans, JSON Lines v7 and current data formats remain; historical files are left untouched.

## 0.5.0 — 2026-10-25

- Publish the facade/core 0.5.0, backends 0.3.0, protocol 0.3.1, Qwen3-TTS 0.4.0 and Qwen3-ASR 0.1.1 libraries, plus the first branded 0.1.0 MOSS, VoxCPM, OmniVoice, CosyVoice3 and IndexTTS packages. Protocol wire version remains v7.
- Add experimental CosyVoice3 reference cloning and per-span styles; add IndexTTS 2.5 source-build support with named emotions, vectors and emotion references. Converted local resources are required for both backends; IndexTTS is not included in standard archives.
- Optimize MOSS, Qwen, VoxCPM2, OmniVoice and IndexTTS CPU, Metal and CUDA paths, with model-specific ownership, cancellation and output checks. Performance results remain tied to their recorded model, device and revision.
- Fix Qwen streaming chunk noise by retaining session-owned causal decoder history. Preserve the eager input layout during CUDA vocoder graph replay.
- Correct VoxCPM2 duration limits to count output patches, bounding each segment to the requested duration and the 30-second playback budget.
- Keep standard Linux/Windows archives on CPU and enable Metal only on macOS; CUDA and dynamic ORT remain explicit source-build options. Preserve JSON Lines v7 and the existing data paths.
- Gate application releases on CPU checks, cross-platform performance contracts, and model-free archive/installer smoke tests. Use fresh CI evidence directories and check Windows commit budgets before GPU inspection.

## 0.4.1 — 2026-10-14

- Automatically migrate default legacy settings, checkpoints and resources without overwriting current data or removing originals. Custom paths and library path resolution remain explicit.
- Keep protocol handshakes lightweight while copying large model resources during preparation; validate old voice bundles before making them visible.
- Preserve completed migration stages and wait for cancelled copy work before preparing another model.

## 0.4.0 — 2026-10-14

- Add whole-chapter audio caching for sealed plans with pinned seeds, preset voices and stable backend resource identities. Cache hits replay without synthesis; cancelled, failed and abandoned candidates are cleaned safely.
- Add scene/paragraph continuation boundaries and bounded chain re-anchoring, with smoother output loudness across segments.
- Retry MOSS Nano first-step empty EOS with a fixed attempt limit, without repeating delivered audio.
- Keep cached playback progress tied to actual consumption and preserve cancellation during cache I/O.
- Publish JSON Lines v7 additive continuation fields in talechime-protocol 0.3.0, core 0.4.0 and backends 0.2.0.

Ordinary tests use deterministic fixtures and do not download models. Real-model listening and cross-platform audio quality remain separate acceptance work.
