"""ltx studio task catalog (web/static/tasks.js), run through Node."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

TASKS_JS = Path(__file__).resolve().parents[1] / "web" / "static" / "tasks.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

MODEL_25 = {
    "configured": True,
    "local": True,
    "is_25": True,
    "has_distilled": True,
    "has_dev": True,
    "has_diffusion_decoder": True,
    "has_distilled_lora": True,
}
MODEL_23 = {**MODEL_25, "is_25": False, "has_diffusion_decoder": False}
MODEL_HF = {**MODEL_25, "local": False, "is_25": False}
#: An LTX-2.5 pack predating the diffusion decoder (no vae_decoder_av weights).
MODEL_25_NO_AV = {**MODEL_25, "has_diffusion_decoder": False}


def _node(script: str) -> object:
    """Run ``script`` with tasks.js loaded as ``t`` and return what it prints as JSON."""
    code = f"const t = require({json.dumps(str(TASKS_JS))});\n{script}"
    out = subprocess.run(["node", "-e", code], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def test_generated_keyframes_flag_on_every_generate_task() -> None:
    result = _node(
        """const ctx = {frames: 49, fps: 24, width: 704, height: 448, seed: 1, inputMeta: () => ({})};
        const out = {};
        for (const task of t.LTX_TASKS.filter((x) => x.cmd === "generate")) {
          const fields = task.fields.map((f) => f.key);
          const args = task.build({generatedKeyframes: 3, beats: [], anchors: []}, ctx);
          const off = task.build({generatedKeyframes: 0, beats: [], anchors: []}, ctx);
          out[task.id] = [fields.includes("generatedKeyframes"),
                          args.join(" ").includes("--num-generated-keyframes 3"),
                          off.includes("--num-generated-keyframes")];
        }
        console.log(JSON.stringify(out));"""
    )
    assert result and all(v == [True, True, False] for v in result.values()), result


def test_generated_keyframes_requirements() -> None:
    cases = _node(
        f"""const r = (v, model, ctx) => t.generateRequires(v, model, ctx);
        const m25 = {json.dumps(MODEL_25)}, m23 = {json.dumps(MODEL_23)}, hf = {json.dumps(MODEL_HF)};
        console.log(JSON.stringify({{
          off23: r({{generatedKeyframes: 0}}, m23, {{frames: 49}}),
          blank23: r({{generatedKeyframes: ""}}, m23, {{frames: 49}}),
          ok25: r({{generatedKeyframes: 3}}, m25, {{frames: 49}}),
          on23: r({{generatedKeyframes: 3}}, m23, {{frames: 49}}),
          hf: r({{generatedKeyframes: 3}}, hf, {{frames: 49}}),
          tooShort: r({{generatedKeyframes: 8}}, m25, {{frames: 9}}),
          autoDuration: r({{generatedKeyframes: 8}}, m25, {{frames: 9, autoDuration: true}}),
          fractional: r({{generatedKeyframes: 1.5}}, m25, {{frames: 49}}),
          negative: r({{generatedKeyframes: -1}}, m25, {{frames: 49}}),
          noCtx: r({{generatedKeyframes: 2}}, m25),
        }}));"""
    )
    assert cases["off23"] is None and cases["blank23"] is None
    assert cases["ok25"] is None and cases["hf"] is None and cases["autoDuration"] is None and cases["noCtx"] is None
    assert "LTX-2.5" in cases["on23"]
    assert "at least 10 frames" in cases["tooShort"]
    assert "whole number" in cases["fractional"] and "whole number" in cases["negative"]


def test_video_decoder_flag_on_every_generate_task() -> None:
    result = _node(
        """const ctx = {frames: 49, fps: 24, width: 704, height: 448, seed: 1, inputMeta: () => ({})};
        const out = {};
        for (const task of t.LTX_TASKS.filter((x) => x.cmd === "generate")) {
          const fields = task.fields.map((f) => f.key);
          const on = task.build({videoDecoder: "diffusion", beats: [], anchors: []}, ctx);
          const conv = task.build({videoDecoder: "conv", beats: [], anchors: []}, ctx);
          const unset = task.build({beats: [], anchors: []}, ctx);
          out[task.id] = [fields.includes("videoDecoder"),
                          on.join(" ").includes("--video-decoder diffusion"),
                          conv.includes("--video-decoder"),
                          unset.includes("--video-decoder")];
        }
        console.log(JSON.stringify(out));"""
    )
    # The flag reaches every generate task, and conv -- explicit or unset -- emits nothing,
    # so an existing session's argv is unchanged.
    assert result and all(v == [True, True, False, False] for v in result.values()), result


def test_video_decoder_requirements() -> None:
    cases = _node(
        f"""const r = (v, model) => t.generateRequires(v, model, {{frames: 49}});
        const m25 = {json.dumps(MODEL_25)}, m23 = {json.dumps(MODEL_23)};
        const hf = {json.dumps(MODEL_HF)}, old25 = {json.dumps(MODEL_25_NO_AV)};
        console.log(JSON.stringify({{
          ok25: r({{videoDecoder: "diffusion"}}, m25),
          on23: r({{videoDecoder: "diffusion"}}, m23),
          conv23: r({{videoDecoder: "conv"}}, m23),
          unset23: r({{}}, m23),
          hf: r({{videoDecoder: "diffusion"}}, hf),
          old25: r({{videoDecoder: "diffusion"}}, old25),
        }}));"""
    )
    assert cases["ok25"] is None
    # conv is the default and must stay available everywhere.
    assert cases["conv23"] is None and cases["unset23"] is None
    # A repo id isn't inspected locally, so the CLI does the refusing.
    assert cases["hf"] is None
    assert "LTX-2.5" in cases["on23"]
    # A 2.5 pack without the weights is refused too -- is_25 alone is not the gate.
    assert "vae_decoder_av" in cases["old25"]


def test_video_decoder_refuses_live_preview() -> None:
    """A preview decodes once per step, which the diffusion decoder cannot do cheaply."""
    cases = _node(
        f"""const m25 = {json.dumps(MODEL_25)};
        const r = (v, ctx) => t.generateRequires(v, m25, ctx);
        console.log(JSON.stringify({{
          diffPreview: r({{videoDecoder: "diffusion"}}, {{frames: 49, preview: true}}),
          diffNoPreview: r({{videoDecoder: "diffusion"}}, {{frames: 49, preview: false}}),
          convPreview: r({{videoDecoder: "conv"}}, {{frames: 49, preview: true}}),
          unsetPreview: r({{}}, {{frames: 49, preview: true}}),
          noCtx: r({{videoDecoder: "diffusion"}}, {{}}),
        }}));"""
    )
    assert "preview" in cases["diffPreview"].lower()
    # conv keeps previews, and the default path is untouched.
    assert cases["diffNoPreview"] is None and cases["convPreview"] is None
    assert cases["unsetPreview"] is None and cases["noCtx"] is None


def test_video_decoder_select_renders_its_hint() -> None:
    """``renderField``'s select case must show ``hint``; it silently dropped it before."""
    app = (Path(__file__).resolve().parents[1] / "web" / "static" / "app.js").read_text()
    select_case = app.split('case "select": {', 1)[1].split('case "check":', 1)[0]
    assert "field-hint" in select_case


def test_distilled_lora_gates_stage_two_pipelines() -> None:
    no_lora = {**MODEL_25, "has_distilled_lora": False}
    cases = _node(
        f"""const m = {json.dumps(no_lora)}, ok = {json.dumps(MODEL_25)};
        const req = (id, v) => t.LTX_TASKS.find((x) => x.id === id).requires(v, m);
        console.log(JSON.stringify({{
          twoStage: t.generateRequires({{pipeline: "two-stage"}}, m),
          hq: t.generateRequires({{pipeline: "two-stages-hq"}}, m),
          explicit: t.generateRequires({{pipeline: "two-stage", distilledLora: "x.safetensors"}}, m),
          oneStage: t.generateRequires({{pipeline: "one-stage"}}, m),
          distilled: t.generateRequires({{pipeline: "distilled"}}, m),
          withLora: t.generateRequires({{pipeline: "two-stage"}}, ok),
          a2v: req("a2v", {{}}),
          retake: req("retake", {{}}),
        }}));"""
    )
    assert "distilled LoRA" in cases["twoStage"] and "distilled LoRA" in cases["hq"]
    assert "distilled LoRA" in cases["a2v"]
    for key in ("explicit", "oneStage", "distilled", "withLora", "retake"):
        assert cases[key] is None, (key, cases[key])


# --- options synced from upstream ltx-2-mlx 0.18.0 ---

CTX = "{frames: 49, fps: 24, width: 704, height: 448, seed: 1, inputMeta: () => ({fps: 24, duration: 4})}"


def _build(task_id: str, values: dict) -> list:
    """``task.build(values)`` with tokens flattened to strings (``{input: x}`` -> ``in:x``)."""
    return _node(
        f"""const task = t.LTX_TASKS.find((x) => x.id === {json.dumps(task_id)});
        const args = task.build({json.dumps(values)}, {CTX});
        console.log(JSON.stringify(args.map((a) => typeof a === "object" ? (a.input ? "in:" + a.input : "path:" + a.path) : a)));"""
    )


def _requires(task_id: str, values: dict, model: dict) -> object:
    return _node(
        f"""const task = t.LTX_TASKS.find((x) => x.id === {json.dumps(task_id)});
        console.log(JSON.stringify(task.requires({json.dumps(values)}, {json.dumps(model)}, {{frames: 49}})));"""
    )


def test_keyframe_task_is_gone() -> None:
    ids = _node("console.log(JSON.stringify(t.LTX_TASKS.map((x) => x.id)))")
    assert "keyframe" not in ids
    cmds = _node("console.log(JSON.stringify(t.LTX_TASKS.map((x) => x.cmd)))")
    assert "keyframe" not in cmds


def test_negative_prompt_and_nag() -> None:
    cfg = _build("t2v", {"pipeline": "two-stage", "negativePrompt": "blur"})
    assert cfg[cfg.index("--negative-prompt") + 1] == "blur" and "--nag" not in cfg
    nag = _build(
        "t2v", {"pipeline": "distilled", "nag": True, "negativePrompt": "blur", "nagScale": 9, "nagVideoOnly": True}
    )
    assert (
        nag[:2] == ["--distilled", "--nag"] and "--nag-video-only" in nag and nag[nag.index("--nag-scale") + 1] == "9"
    )
    # Without NAG the distilled path never gets a negative prompt (the CLI would reject it) ...
    assert "--negative-prompt" not in _build("t2v", {"pipeline": "distilled", "negativePrompt": "blur"})
    # ... and the form says why instead.
    assert "NAG" in _requires("t2v", {"pipeline": "distilled", "negativePrompt": "blur"}, MODEL_25)
    assert "negative prompt" in _requires("t2v", {"pipeline": "distilled", "nag": True}, MODEL_25)
    assert _requires("t2v", {"pipeline": "dfr", "nag": True, "negativePrompt": "x"}, MODEL_25) is None


def test_refine_audio_and_dfr() -> None:
    assert "--refine-audio" in _build("t2v", {"pipeline": "two-stage", "refineAudio": True})
    assert "--refine-audio" not in _build("t2v", {"pipeline": "two-stages-hq", "refineAudio": True})
    dfr = _build(
        "t2v", {"pipeline": "dfr", "spatialUpscalings": "2", "temporalUpscalings": "1", "generatedKeyframes": 3}
    )
    assert dfr[0] == "--dfr" and "--spatial-upscalings" in dfr and "--temporal-upscalings" in dfr
    assert "--num-generated-keyframes" not in dfr  # DFR places its own keyframes
    assert "--spatial-upscalings" not in _build("t2v", {"pipeline": "dfr"})
    assert "LTX-2.5" in _requires("t2v", {"pipeline": "dfr"}, MODEL_23)


def test_image_bindings() -> None:
    assert _build("i2v", {"image": "a.png"})[-4:] == ["--image", "in:a.png", "0", "1"]
    assert _build("i2v", {"image": "a.png", "binding": "guide"})[-1] == "guide"
    flf = _build("flf2v", {"first": "a.png", "last": "b.png", "bindings": "guide"})
    assert flf[-10:] == ["--image", "in:a.png", "0", "1", "guide", "--image", "in:b.png", "last", "1", "guide"]
    anchors = _build("anchors", {"anchors": [{"image": "a.png", "time": 1, "binding": "replace"}]})
    assert anchors[-5:] == ["--image", "in:a.png", "24", "1", "replace"]


def test_prompt_relay_on_audio() -> None:
    args = _build(
        "story", {"beats": [{"text": "a"}, {"text": "b"}], "relayAudioStrength": 0.5, "relayAudioEpsilon": 0.01}
    )
    assert args[args.index("--relay-audio-strength") + 1] == "0.5"
    assert args[args.index("--relay-audio-epsilon") + 1] == "0.01"


def test_distilled_a2v_retake_extend() -> None:
    a2v = _build("a2v", {"audio": "s.wav", "pipeline": "distilled", "cfg": 3, "negativePrompt": "x"})
    assert "--distilled" in a2v and "--cfg-scale" not in a2v and "--negative-prompt" not in a2v
    assert "--dfr" in _build("a2v", {"audio": "s.wav", "pipeline": "dfr"})
    dev = _build("a2v", {"audio": "s.wav", "cfg": 3, "teacache": True})
    assert "--distilled" not in dev and "--cfg-scale" in dev and "--enable-teacache" in dev
    assert "--enable-teacache" not in _build("a2v", {"audio": "s.wav", "pipeline": "distilled", "teacache": True})
    assert "TeaCache" in _requires("a2v", {"teacache": True}, MODEL_25)
    retake = _build("retake", {"video": "v.mp4", "pipeline": "distilled", "stg": 1})
    assert "--distilled" in retake and "--stg-scale" not in retake
    extend = _build(
        "extend",
        {
            "video": "v.mp4",
            "addSeconds": 1,
            "pipeline": "distilled",
            "direction": "before",
            "anchors": [{"image": "a.png", "time": 9}],
        },
    )
    # Distilled extend continues after the video only; anchor frames count the new frames (clamped to 8 x 3 - 1).
    assert "--direction" not in extend and extend[-4:] == ["--image", "in:a.png", "23", "1"]
    # The distilled variants need the distilled transformer, not the dev one.
    no_dev = {**MODEL_25, "has_dev": False}
    for task in ("a2v", "retake", "extend"):
        assert _requires(task, {"pipeline": "distilled"}, no_dev) is None, task
        assert "dev transformer" in _requires(task, {}, no_dev), task


def test_tiling_left_on_generate_only() -> None:
    # Upstream refuses --tile-* on pipelines that ignore it (a2v, ic-lora, ...).
    tiled = _node(
        "console.log(JSON.stringify(t.LTX_TASKS.filter((x) => x.blocks && x.blocks.tiling).map((x) => x.cmd)))"
    )
    assert set(tiled) == {"generate"}


def test_sdr_to_hdr_task() -> None:
    args = _build(
        "hdr-ic-lora",
        {
            "source": "sdr.mp4",
            "hdrLora": "/l.safetensors",
            "textEmbeddings": "/e.safetensors",
            "exrColorspace": "acescct",
            "highQuality": True,
        },
    )
    assert args == [
        "--input",
        "in:sdr.mp4",
        "--hdr-lora",
        "path:/l.safetensors",
        "--text-embeddings",
        "path:/e.safetensors",
        "--exr-colorspace",
        "acescct",
        "--high-quality",
    ]
    assert "LTX-2.5" in _requires("hdr-ic-lora", {}, MODEL_23)
    assert _requires("hdr-ic-lora", {}, MODEL_25) is None
    blocks = _node('console.log(JSON.stringify(t.LTX_TASKS.find((x) => x.id === "hdr-ic-lora").blocks))')
    assert "prompt" not in blocks and "quantize" not in blocks


def test_ic_lora_runs_on_25_with_a_25_lora() -> None:
    assert (
        _requires("ic-lora", {"loras": [{"path": "Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details"}]}, MODEL_25) is None
    )
    assert "LTX-2.3 IC-LoRA" in _requires(
        "ic-lora", {"loras": [{"path": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control"}]}, MODEL_25
    )
    assert _requires("ic-lora", {"loras": [{"path": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control"}]}, MODEL_23) is None
