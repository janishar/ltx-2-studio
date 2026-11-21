# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the project is pre-1.0 (`0.x.y`), breaking changes bump `y` and additive
changes bump `z`. See [`docs/PIPELINE_MATURITY.md`](docs/PIPELINE_MATURITY.md)
for per-pipeline stability guarantees.

## [Unreleased]

### Synced

- **Upstream ltx-2-mlx 0.18.0** (`747b30e`, 2026-10-26) merged. Breaking for
  callers: the `keyframe` command and `KeyframeInterpolationPipeline` are gone
  (use `generate --two-stage` with `guide` image bindings), `--image` takes a
  `replace`/`guide` binding, `ltx_core_mlx.utils.video` is removed, Prompt Relay
  also gates the audio cross-attention, and `hdr-ic-lora` is the ACEScct
  SDR-to-HDR pipeline. Upstream release notes follow below.
- ltx studio covers the new upstream options (see `web/README.md`) and drops the
  keyframe task.

### Features

- **Official LTX-2.5 weights, converted on load.** `--model` accepts a directory
  of the official Lightricks LTX-2.5 files; weights are converted to the MLX
  layout in memory and quantized with `--quantize-on-load {8,4,none}`. Only
  configs and tokenizer assets are cached, in `<repo>/.cache/`.
- **Mode launcher** (`scripts/ltx_run.py`) for every generation path, with a
  model capability check.
- **ltx studio** (`web/`): stdlib-only local web UI for every command, with
  sessions, input library, job queue, streaming log, take actions (reuse
  settings, chain, frames, video/audio reuse) and a timeline editor that
  combines clips across sessions.
- **Optional live preview** in ltx studio: stepwise previews streamed into the
  viewer while denoising, configurable interval, clip length and position, with
  a per-take preview scrubber.
- VS Code launch, task and settings configurations.
- **Diffusion video decoder** (`generate --video-decoder diffusion`, LTX-2.5),
  synced from upstream ltx-2-mlx 0.15.6: an opt-in alternative to the conv VAE
  decoder that finishes the latent→pixel step with one diffusion evaluation,
  sharper on fine detail and several times slower. `conv` stays the default and
  every existing decode path is byte-identical. Single tile in v1, refused above
  `LTX2_DIFFVAE_MAX_TOKENS` (512×768×49) before any generation starts.
  - Works on the **official Lightricks LTX-2.5 files**, not just mlx-forge packs:
    the optional `ltx-2.5-video-vae-bf16.safetensors` now becomes `vae_encoder_av`
    + `vae_decoder_av` in the virtual pack (`VIRTUAL_PACK_FORMAT` 2, so existing
    virtual packs rebuild — header-only, seconds). A download without that file
    still resolves and simply has no diffusion decoder. Note that a *truncated*
    copy of it now fails every command, as for any other official file.
  - **Not compatible with live previews**: previews decode one window per step,
    which this decoder cannot do cheaply. `generate`, ltx studio and the Python
    API each refuse the combination up front rather than silently using conv.
  - ltx studio exposes it as **Video decoder** on the generate tasks, refused with
    an explanation on models without the weights and when live preview is on.
  - **Tiled decode** (synced from upstream 0.15.6+, `effd115`): the decode is tiled
    automatically to fit `LTX2_VAE_DECODE_BUDGET_GB` (default: half of unified
    memory), so there is no longer a resolution ceiling —
    `LTX2_DIFFVAE_MAX_TOKENS` now applies only to a forced one-tile decode.
    `--diffvae-tile FRAMES HEIGHT WIDTH` overrides the tile size.
- **Generated keyframe slots** (`generate --num-generated-keyframes N`, LTX-2.5),
  synced from upstream ltx-2-mlx 0.15.5: N evenly spaced single-pixel-frame slots
  denoised with stage 1, on all four generate modes; refused before any Gemma load
  on packs without `use_keyframes_abs_pos_embedding`. ltx studio exposes it as
  **Generated keyframes** on the generate tasks.

### Fixed

- Diffusion decoder tile sizing on **official weights**: the decode budget charged
  the placeholder file's size (~32 KB) instead of the 0.78 GB of weights behind it,
  leaving the tile sizer that much headroom it did not have.
- `virtual_source_info` / `is_virtual_file` raised `MemoryError` on a file that is
  not safetensors (eight junk bytes decode to a header length near `2**63`, and the
  read was unbounded) instead of answering "not virtual". The header read is now
  bounded by the file size.
- Test suite: MLX 0.32 turns on TF32 for fp32 GPU matmuls by default (~8e-4
  relative error), which broke the fp32 numerics tests against their numpy
  references. `tests/conftest.py` restores true fp32 for the test session;
  production is unaffected, since every model runs in bf16.

### Changed

- LTX-2.5 renders now apply the learned keyframe absolute-position embedding to
  the first latent frame (synced from upstream 0.15.5). It was loaded but never
  applied, so 2.5 output was slightly off the reference on frame 0; 2.5 outputs
  shift, 2.3 output is unchanged. Also applies to the official LTX-2.5 files
  converted on load.

- The CLI no longer defaults to a hosted model: `--model` falls back to
  `$LTX_MODEL` and exits with an error when neither is set.
- Weight-gated tests read local pack paths from `LTX_TEST_MODEL_DIR` (LTX-2.3
  int8) and `LTX_TEST_LTX25_PACK_DIR` (LTX-2.5 int8) instead of a fixed
  Hugging Face cache location.
- Releases are cut manually with `scripts/bump_version.py`,
  `scripts/validate_versions.py` and `scripts/generate_changelog.py`; the
  automated release workflows were removed.

## [0.18.0](https://github.com/dgrauet/ltx-2-mlx/compare/v0.17.0...v0.18.0) (2026-10-22)


### ⚠ BREAKING CHANGES

* `ltx_core_mlx.utils.video` (`load_video_frames_normalized`, `load_video_for_encoding`) is removed. Use `ltx_pipelines_mlx.utils.media_io.decode_video_by_frame` + `video_preprocess`, which match upstream's preprocessing.
* `ltx-2-mlx keyframe` and `KeyframeInterpolationPipeline` are removed, as upstream. Use `ltx-2-mlx generate --two-stage --image start.png 0 1.0 guide --image end.png last 1.0 guide --refine-audio` (Python: `TI2VidTwoStagesPipeline` with `ImageConditioningInput.guide(...)` images and `refine_audio=True`). It runs 30 stage-1 steps where `keyframe` defaulted to 20.
* `ImageConditioningInput` is now a frozen dataclass `(path, strength, binding, crf)`. Build it with `ImageConditioningInput.at(path, frame_idx, strength, crf)` (the old rule: frame 0 replaces, later frames guide), `.replace(...)` or `.guide(...)` instead of `ImageConditioningInput(path, frame_idx, strength, crf)`. On the CLI, `--image PATH FRAME_IDX STRENGTH [BINDING] [CRF]` takes `auto` (default, unchanged), `replace` or `guide`; an `auto` anchor at a negative index (`-num_frames` included) is now a guide.

### Features

* **pipelines:** add --refine-audio to generate --two-stage (upstream v1.5.0) ([#226](https://github.com/dgrauet/ltx-2-mlx/issues/226)) ([69b1cda](https://github.com/dgrauet/ltx-2-mlx/commit/69b1cdaaf152da31c100b632ca18f7a061e591db))
* **pipelines:** export A2VidDistilledPipeline, A2VidDFRPipeline and ExtendDistilledPipeline from ltx_pipelines_mlx ([#233](https://github.com/dgrauet/ltx-2-mlx/issues/233)) ([1d61027](https://github.com/dgrauet/ltx-2-mlx/commit/1d61027c63caa5aa4adc1edd050476e79036cf43))
* remove the keyframe command and KeyframeInterpolationPipeline (upstream v1.5.0) ([#229](https://github.com/dgrauet/ltx-2-mlx/issues/229)) ([17ff317](https://github.com/dgrauet/ltx-2-mlx/commit/17ff317cb6a9d54e440219723afa88f7c7d71688))
* replace and guide bindings for --image (upstream v1.5.0) ([#227](https://github.com/dgrauet/ltx-2-mlx/issues/227)) ([03597a9](https://github.com/dgrauet/ltx-2-mlx/commit/03597a9e5675b5e3b62b84856023c597b65c1c0a))


### Bug Fixes

* **pipelines:** close the gaps found by the v1.5.0 sync audit ([#232](https://github.com/dgrauet/ltx-2-mlx/issues/232)) ([8efbfef](https://github.com/dgrauet/ltx-2-mlx/commit/8efbfef427afd873f25d976231a87922786fe39e))
* **pipelines:** tile the DFR spatial epilogue on one grid of tiles up to 32 cells, as upstream v1.5.0 (`--spatial-upscalings 2` renders change; about 2x faster at 1536x1024) ([#228](https://github.com/dgrauet/ltx-2-mlx/issues/228)) ([1d67857](https://github.com/dgrauet/ltx-2-mlx/commit/1d678573e36380c6a730b38f42b5372032831c1a))


### Code Refactoring

* drop the dead ltx_core_mlx.utils.video module and fold the prompt-encode helpers ([#233](https://github.com/dgrauet/ltx-2-mlx/issues/233)) ([1d61027](https://github.com/dgrauet/ltx-2-mlx/commit/1d61027c63caa5aa4adc1edd050476e79036cf43))

## [0.17.0](https://github.com/dgrauet/ltx-2-mlx/compare/v0.16.3...v0.17.0) (2026-10-20)


### ⚠ BREAKING CHANGES

* generate --distilled / --dfr with --segment now also gates audio_attn2 (audio relay strength 1.0 by default, as the reference ComfyUI node); --relay-audio-strength 0 reproduces the previous renders bit for bit. The CFG modes keep the video-only relay by default.

### Features

* **core:** unfused LoRAs under --low-ram block streaming ([#213](https://github.com/dgrauet/ltx-2-mlx/issues/213)) ([9e4a1a5](https://github.com/dgrauet/ltx-2-mlx/commit/9e4a1a54194460547a103334b5e06382724fbba6)), closes [#192](https://github.com/dgrauet/ltx-2-mlx/issues/192)
* **pipelines:** audio-to-video on the DFR base path (a2v --dfr) ([#219](https://github.com/dgrauet/ltx-2-mlx/issues/219)) ([5fed9e2](https://github.com/dgrauet/ltx-2-mlx/commit/5fed9e2a588102c231658d2a2b7be1ef7bf350b4))
* **pipelines:** capture and resume the distilled stage 1 (return_stage1 / stage1) ([#217](https://github.com/dgrauet/ltx-2-mlx/issues/217)) ([fa79407](https://github.com/dgrauet/ltx-2-mlx/commit/fa79407684ec3d5cc3955228b9e0a7312093e166))
* prompt relay on the audio cross-attention (audio_attn2) ([#218](https://github.com/dgrauet/ltx-2-mlx/issues/218)) ([0879826](https://github.com/dgrauet/ltx-2-mlx/commit/087982635bc25d9037367d204e39a56db73b0254))


### Bug Fixes

* **ic-lora:** run stage 2 on the reloaded clean transformer ([#220](https://github.com/dgrauet/ltx-2-mlx/issues/220)) ([5438924](https://github.com/dgrauet/ltx-2-mlx/commit/5438924f8cf950e6cad25549bc32612da5999548))
* **pipelines:** evaluate the image encode and the a2v upsample before their encoder is freed ([#216](https://github.com/dgrauet/ltx-2-mlx/issues/216)) ([aaa3d51](https://github.com/dgrauet/ltx-2-mlx/commit/aaa3d5128cd1390ca543ab98e7d1abe4308e6274))
* **pipelines:** refuse stage-1 resume on DFR and 2.3 packs before the a2v --dfr audio encode ([#224](https://github.com/dgrauet/ltx-2-mlx/issues/224)) ([4fee375](https://github.com/dgrauet/ltx-2-mlx/commit/4fee3756660860b47e5a4a21580226cda7460847))
* **pipelines:** retake regenerates the audio tokens that overlap the window in time ([#222](https://github.com/dgrauet/ltx-2-mlx/issues/222)) ([fc399f3](https://github.com/dgrauet/ltx-2-mlx/commit/fc399f3e911fff960aaa23b54288b4062d6e48ea))


### Documentation

* align docs and CLI help with the code before 0.17.0 ([#225](https://github.com/dgrauet/ltx-2-mlx/issues/225)) ([e7e03fc](https://github.com/dgrauet/ltx-2-mlx/commit/e7e03fcbdaa6993368237c40b4d7aa4055b6ac0f))
* ic-lora runs on 2.5 with the published 2.5 IC-LoRAs ([#221](https://github.com/dgrauet/ltx-2-mlx/issues/221)) ([1b99b83](https://github.com/dgrauet/ltx-2-mlx/commit/1b99b83f7934ad359a2d82b509b67220c35de23f))

## [0.16.3](https://github.com/dgrauet/ltx-2-mlx/compare/v0.16.2...v0.16.3) (2026-10-09)


### Features

* distilled audio-to-video (a2v --distilled) ([#201](https://github.com/dgrauet/ltx-2-mlx/issues/201)) ([51a9967](https://github.com/dgrauet/ltx-2-mlx/commit/51a9967df86fd7a9811244a7bd9872155c370c02))
* distilled extend (extend --distilled) ([#209](https://github.com/dgrauet/ltx-2-mlx/issues/209)) ([04e2dd0](https://github.com/dgrauet/ltx-2-mlx/commit/04e2dd00795fcceb3fae65694f7eb8d87fa92d45))
* distilled retake (retake --distilled) ([#204](https://github.com/dgrauet/ltx-2-mlx/issues/204)) ([3e292d7](https://github.com/dgrauet/ltx-2-mlx/commit/3e292d7957e5d1f3540ae26eb624d7558ca049e6))
* normalized attention guidance (nag) for the distilled path ([#207](https://github.com/dgrauet/ltx-2-mlx/issues/207)) ([88e1d35](https://github.com/dgrauet/ltx-2-mlx/commit/88e1d356e157561cbf0fbb949dd8c6a578118b6e))


### Bug Fixes

* **a2v:** evaluate the source audio tokens before freeing the audio encoder ([#208](https://github.com/dgrauet/ltx-2-mlx/issues/208)) ([9c8c05e](https://github.com/dgrauet/ltx-2-mlx/commit/9c8c05ebc33a2b3b59ea57cab84e366383f9534a))
* **pipelines:** evaluate the retake source encode before the DiT loads, tile it like upstream ([#203](https://github.com/dgrauet/ltx-2-mlx/issues/203)) ([51b0332](https://github.com/dgrauet/ltx-2-mlx/commit/51b0332bd9d5f6560f8a34b2888daef33598d37a))


### Documentation

* align docs and CLI help with the code before 0.16.3 ([#210](https://github.com/dgrauet/ltx-2-mlx/issues/210)) ([00ca7c0](https://github.com/dgrauet/ltx-2-mlx/commit/00ca7c03fbef19c6d9f6ad43db69ec9b5716fd38))
* generate --distilled with start and end images as a faster keyframe alternative on 2.5 ([#206](https://github.com/dgrauet/ltx-2-mlx/issues/206)) ([d70f6af](https://github.com/dgrauet/ltx-2-mlx/commit/d70f6afec9db6c06b2b57cf36b25ff9178767775))

## [0.16.2](https://github.com/dgrauet/ltx-2-mlx/compare/v0.16.1...v0.16.2) (2026-10-07)


### Features

* **core:** opt-in block-sparse video self-attention for the distilled stage 2 (LTX2_SOL_TAU) ([#196](https://github.com/dgrauet/ltx-2-mlx/issues/196)) ([eed73a2](https://github.com/dgrauet/ltx-2-mlx/commit/eed73a245134ff576386732d4441224b53427dfb))


### Bug Fixes

* center-crop control videos like upstream video_preprocess ([#198](https://github.com/dgrauet/ltx-2-mlx/issues/198)) ([8605f32](https://github.com/dgrauet/ltx-2-mlx/commit/8605f326edb736e50922f5fc40c01778e8a6d17a)), closes [#194](https://github.com/dgrauet/ltx-2-mlx/issues/194)
* **samplers:** res2s re-applies the conditioning mask after SDE noise injection ([#200](https://github.com/dgrauet/ltx-2-mlx/issues/200)) ([82d362f](https://github.com/dgrauet/ltx-2-mlx/commit/82d362fbf7af9433220bcae266063157a7d13d8e))

## [0.16.1](https://github.com/dgrauet/ltx-2-mlx/compare/v0.16.0...v0.16.1) (2026-10-06)


### Features

* **core:** opt-in unfused LoRA adapters (LTX2_LORA_MODE=unfused) ([#191](https://github.com/dgrauet/ltx-2-mlx/issues/191)) ([43c1a9e](https://github.com/dgrauet/ltx-2-mlx/commit/43c1a9e6585939c88d6998013bed9fbbe73cff2d))


### Bug Fixes

* match upstream image-conditioning preprocessing ([#193](https://github.com/dgrauet/ltx-2-mlx/issues/193)) ([bfa5755](https://github.com/dgrauet/ltx-2-mlx/commit/bfa5755371a973651ea218ac3b56dcd34aa92c45)), refs [#188](https://github.com/dgrauet/ltx-2-mlx/issues/188)

## [0.16.0](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.12...v0.16.0) (2026-10-04)


### ⚠ BREAKING CHANGES

* hdr-ic-lora is now upstream v1.4's single-stage ACEScct SDR-to-HDR IC-LoRA on LTX-2.5 packs (HLG mp4 + EXR frames). It no longer accepts --prompt, -H/-W/-f, --lora, --video-conditioning, --stage1-steps/--stage2-steps, --skip-stage-2, --image or --tile-*; the .hdr.npz output and LTX-2.3 (LogC3) HDR are gone.

### Features

* acescct colour, hlg and exr media for hdr ([#182](https://github.com/dgrauet/ltx-2-mlx/issues/182)) ([e4bf87d](https://github.com/dgrauet/ltx-2-mlx/commit/e4bf87db55185a70602ad4ca31b2a8418fd5eb3b))
* **core:** opt-in float16 compute for DiT attention and feed-forward (LTX2_COMPUTE_DTYPE) ([#171](https://github.com/dgrauet/ltx-2-mlx/issues/171)) ([b2b813d](https://github.com/dgrauet/ltx-2-mlx/commit/b2b813df18a58dcd11c7d38df399cb92cdc7f395))
* **core:** run the DiT without an audio stream ([#181](https://github.com/dgrauet/ltx-2-mlx/issues/181)) ([2131415](https://github.com/dgrauet/ltx-2-mlx/commit/213141573e3f017c511d0d2de1fe6c79a381e616))
* **pipelines:** accept `last` and negative FRAME_IDX in --image ([#167](https://github.com/dgrauet/ltx-2-mlx/issues/167)) ([d3785c5](https://github.com/dgrauet/ltx-2-mlx/commit/d3785c54e68fd456bb8cf79a3e4e58ef981e130e))
* replace hdr-ic-lora with the upstream ACEScct SDR-to-HDR pipeline ([#183](https://github.com/dgrauet/ltx-2-mlx/issues/183)) ([0e9f642](https://github.com/dgrauet/ltx-2-mlx/commit/0e9f64223557b44c67c9db5456c8b5d6882ee5c3))


### Bug Fixes

* **cli:** stop accepting --tile-* on pipelines that ignore it ([#178](https://github.com/dgrauet/ltx-2-mlx/issues/178)) ([08facfe](https://github.com/dgrauet/ltx-2-mlx/commit/08facfe67d0d2305342ae351d1d970573bb95ca3))
* **loader:** keep the scales/biases dtype when fusing a LoRA into a quantized weight ([#186](https://github.com/dgrauet/ltx-2-mlx/issues/186)) ([f3c5bad](https://github.com/dgrauet/ltx-2-mlx/commit/f3c5bad7d559aa26843f873a10aa1b730691e8ab))
* **pipelines:** floor off-grid frame counts before sizing the audio ([#177](https://github.com/dgrauet/ltx-2-mlx/issues/177)) ([ee1d585](https://github.com/dgrauet/ltx-2-mlx/commit/ee1d585222c28336a5d900d903274f9f0c9c1c0a))
* **pipelines:** freeze the stage-2 audio of the two-stage pipeline ([#173](https://github.com/dgrauet/ltx-2-mlx/issues/173)) ([6f05eaa](https://github.com/dgrauet/ltx-2-mlx/commit/6f05eaaa3094989c8d1c0f65a9be4f953b2b82c0))
* **pipelines:** honour --frame-rate in a2v positions and keyframe audio length ([#176](https://github.com/dgrauet/ltx-2-mlx/issues/176)) ([4254a8f](https://github.com/dgrauet/ltx-2-mlx/commit/4254a8f5e77145027647b4c0af3bf693bcbb7a8e))
* **pipelines:** rebuild the LipDub stage-2 audio reference from stage 1 ([#174](https://github.com/dgrauet/ltx-2-mlx/issues/174)) ([e3d0275](https://github.com/dgrauet/ltx-2-mlx/commit/e3d02756119e525d12108e76e65a611478c7b48b))
* **pipelines:** resolve the image conditioning CRF from the model generation ([#187](https://github.com/dgrauet/ltx-2-mlx/issues/187)) ([2524595](https://github.com/dgrauet/ltx-2-mlx/commit/2524595c8c9b34c02aae8dcb23ccab238b47381a))
* **pipelines:** run the DFR spatial epilogue as pinned windows, 2x2 then 4x4 ([#180](https://github.com/dgrauet/ltx-2-mlx/issues/180)) ([8de47e1](https://github.com/dgrauet/ltx-2-mlx/commit/8de47e183dc7ad40ea22f50c0b476ea2198afbf5))
* **pipelines:** run the HQ two-stage refine with the res_2s sampler ([#175](https://github.com/dgrauet/ltx-2-mlx/issues/175)) ([d612feb](https://github.com/dgrauet/ltx-2-mlx/commit/d612febe00fe7014e85eece848503543479c4999))
* **pipelines:** sample LTX-2.5 distilled stage 2 with ancestral Euler ([#172](https://github.com/dgrauet/ltx-2-mlx/issues/172)) ([5c1ca4a](https://github.com/dgrauet/ltx-2-mlx/commit/5c1ca4a3f416751149be572cdcff34b72f260852))
* **pipelines:** start DFR temporal tiles on a keyframe plane with a pinned prefix ([#179](https://github.com/dgrauet/ltx-2-mlx/issues/179)) ([57794bb](https://github.com/dgrauet/ltx-2-mlx/commit/57794bb08ddd38443806865a5421b2addffcbcc5))
* stop hdr-ic-lora crashing under LTX2_COMPUTE_DTYPE, plus pre-release audit fixes ([#189](https://github.com/dgrauet/ltx-2-mlx/issues/189)) ([552b512](https://github.com/dgrauet/ltx-2-mlx/commit/552b5129b3887870231c75a735d8ddcb13aca877))
* **trainer:** save LoRA factors C-contiguous ([#169](https://github.com/dgrauet/ltx-2-mlx/issues/169)) ([4b18bc6](https://github.com/dgrauet/ltx-2-mlx/commit/4b18bc6828e0a57e7b77e70848ca2b1bfcf06201))


### Documentation

* align readme, claude.md and docs with the code before 0.16.0 ([#190](https://github.com/dgrauet/ltx-2-mlx/issues/190)) ([75c463e](https://github.com/dgrauet/ltx-2-mlx/commit/75c463ea0289f1e392ca523405162c2eb2d9c45f))

## [0.15.12](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.11...v0.15.12) (2026-09-27)


### Features

* **pipelines:** TeaCache stage-1 acceleration for a2v ([#129](https://github.com/dgrauet/ltx-2-mlx/issues/129)) ([45d1b70](https://github.com/dgrauet/ltx-2-mlx/commit/45d1b7006d328035e4351ba0fb99b27192ba6c1a))


### Bug Fixes

* **core:** run the DurationHead pooler attention through fused SDPA ([#124](https://github.com/dgrauet/ltx-2-mlx/issues/124)) ([3e4ea99](https://github.com/dgrauet/ltx-2-mlx/commit/3e4ea99c1eb41f1678ed5904bdb6cd23522f9d20))
* **pipelines:** keep the terminal sigma when stage steps are shortened ([#141](https://github.com/dgrauet/ltx-2-mlx/issues/141)) ([14ee96f](https://github.com/dgrauet/ltx-2-mlx/commit/14ee96f5267515149faa3427d16c6b8c18a5c10c))
* **pipelines:** reject a2v audio shorter than the requested clip ([#165](https://github.com/dgrauet/ltx-2-mlx/issues/165)) ([7db16c2](https://github.com/dgrauet/ltx-2-mlx/commit/7db16c2d2c1a7bdf0be18a55fc03121c5ad4ba7c)), closes [#164](https://github.com/dgrauet/ltx-2-mlx/issues/164)
* **scripts:** pass frame_rate in calibrate_teacache, clear ty findings, make ty blocking ([#166](https://github.com/dgrauet/ltx-2-mlx/issues/166)) ([1d3f522](https://github.com/dgrauet/ltx-2-mlx/commit/1d3f5227b03330c0665b5a97d4c58d42e7e7ade4))

## [0.15.11](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.10...v0.15.11) (2026-09-26)


### Features

* **pipelines:** user-supplied negative_prompt on every CFG pipeline ([#155](https://github.com/dgrauet/ltx-2-mlx/issues/155)) ([a8b92ff](https://github.com/dgrauet/ltx-2-mlx/commit/a8b92ff876966dcf5d2d5fd26c0892cecabc9034))
* **trainer:** per-step metrics callback with loss and lr ([#154](https://github.com/dgrauet/ltx-2-mlx/issues/154)) ([3e199e5](https://github.com/dgrauet/ltx-2-mlx/commit/3e199e5fe9e2bcc394ee9df698514b5a3b782397))

## [0.15.10](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.9...v0.15.10) (2026-09-26)


### Features

* **core:** keyframe-aware diffusion decode for dfr (--video-decoder diffusion) ([#156](https://github.com/dgrauet/ltx-2-mlx/issues/156)) ([86f6b94](https://github.com/dgrauet/ltx-2-mlx/commit/86f6b941446e10237bf0d7558efd00a673bd5cac))
* **pipelines:** dfr spatial epilogue (--spatial-upscalings 2) ([#161](https://github.com/dgrauet/ltx-2-mlx/issues/161)) ([714f71b](https://github.com/dgrauet/ltx-2-mlx/commit/714f71b6fcd679450f7d429b49aa59724d2d9538))
* **pipelines:** dfr temporal rounds (--temporal-upscalings) ([#158](https://github.com/dgrauet/ltx-2-mlx/issues/158)) ([15e7f00](https://github.com/dgrauet/ltx-2-mlx/commit/15e7f002f8944d5c647286ef801c595a4f28ac6f))


### Bug Fixes

* **core:** frozen modality streams use sigma 0 like upstream (a2v, lipdub, retake shift) ([#159](https://github.com/dgrauet/ltx-2-mlx/issues/159)) ([9b91fe2](https://github.com/dgrauet/ltx-2-mlx/commit/9b91fe24481a99afb0a023c2e0c8187ccd763e11))
* **core:** ic-lora reference positions follow the frame rate; diffusion decoder casts its input ([#153](https://github.com/dgrauet/ltx-2-mlx/issues/153)) ([ab7a2b0](https://github.com/dgrauet/ltx-2-mlx/commit/ab7a2b0d6f364a4a3fc2b64a7f2af8c2c028b8dc))
* **core:** upstream-iso modality tiling (interval conditioning keep, seam split, position normalize) ([#160](https://github.com/dgrauet/ltx-2-mlx/issues/160)) ([84e22ab](https://github.com/dgrauet/ltx-2-mlx/commit/84e22abf6eed3e23eedd47de1477aa6c7c000602))
* **pipelines:** dfr keyframe decode follow-ups (tie-break, stderr notes, quiet conv note) ([#157](https://github.com/dgrauet/ltx-2-mlx/issues/157)) ([3b2e77f](https://github.com/dgrauet/ltx-2-mlx/commit/3b2e77fd73af5f08961f4436ae979c0579d5deed))


### Documentation

* the dfr detailing lora is a gated hf repo; name the licence page on failure ([#151](https://github.com/dgrauet/ltx-2-mlx/issues/151)) ([7296f23](https://github.com/dgrauet/ltx-2-mlx/commit/7296f236acf12cbf7f7653e3d0acdd4174d7be1e))

## [0.15.9](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.8...v0.15.9) (2026-09-21)


### Features

* **pipelines:** dfr base path (generate --dfr) on ltx-2.5 packs ([#150](https://github.com/dgrauet/ltx-2-mlx/issues/150)) ([f848f77](https://github.com/dgrauet/ltx-2-mlx/commit/f848f77a8f6ceff8193c731a7bdafa91b9bdf2dd))


### Documentation

* pipelines guide with decision tree, per-pipeline cards and a flag matrix ([#148](https://github.com/dgrauet/ltx-2-mlx/issues/148)) ([4abe012](https://github.com/dgrauet/ltx-2-mlx/commit/4abe0129376117c11cc9f4560f2a2b65baf013da))

## [0.15.8](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.7...v0.15.8) (2026-09-20)


### Bug Fixes

* **core:** conv VAE decode tiling estimate measured, spatial tiles in the auto path ([#146](https://github.com/dgrauet/ltx-2-mlx/issues/146)) ([8dc80b4](https://github.com/dgrauet/ltx-2-mlx/commit/8dc80b483a5144f8ef39c5a40b5b74694c0b6625))

## [0.15.7](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.6...v0.15.7) (2026-09-19)


### Features

* **pipelines:** tiled decode for the diffusion video decoder (--diffvae-tile, auto budget sizing) ([#144](https://github.com/dgrauet/ltx-2-mlx/issues/144)) ([effd115](https://github.com/dgrauet/ltx-2-mlx/commit/effd115ca2b66906cb4bf41a0ecfe1a9666b253d))

## [0.15.6](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.5...v0.15.6) (2026-09-17)


### Features

* **core:** diffusion video decoder for LTX-2.5 (opt-in, single tile) ([#139](https://github.com/dgrauet/ltx-2-mlx/issues/139)) ([b88e35e](https://github.com/dgrauet/ltx-2-mlx/commit/b88e35e275db3a5c066a0581926cac93fc43e330))

## [0.15.5](https://github.com/dgrauet/ltx-2-mlx/compare/v0.15.4...v0.15.5) (2026-09-14)


### Features

* **core:** generated keyframe slots + keyframe absolute-position marker (LTX 2.5) ([#135](https://github.com/dgrauet/ltx-2-mlx/issues/135)) ([45c5c53](https://github.com/dgrauet/ltx-2-mlx/commit/45c5c53ae9ed608a895b93ed2885ad5dc89d9b23))

## 0.15.4 and earlier

This project is a standalone fork. Changes up to and including `0.15.4` are
recorded in the git history (`git log v0.15.4`, or `git log 461df21` if the
tag is not present locally).
