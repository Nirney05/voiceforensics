"""VoiceForensics on a Hugging Face Gradio Space.

One Space serves two things on the same port:
  /    a simple upload page, using the same models and decision rules as the full web app
  /v1  the full web app's API. The website runs elsewhere (Vercel) and forwards its /api calls here.
Everything runs on CPU, so a visitor never uses up a GPU quota. Uploaded audio is deleted after analysis, unless a
website visitor chooses to keep it for one hour, which the stress tests need.

Set the Space variable VF_ALLOWED_ORIGINS to the website's address, for example https://example.vercel.app.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

try:  # Present on Hugging Face Spaces. ZeroGPU needs it imported before torch.
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from cryptography.fernet import Fernet
from starlette.routing import Mount

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
os.chdir(HERE)

# The API and its worker read these. The audio key lives only in memory: a restart makes old uploads unreadable.
for name, value in {
    "VF_PROFILE": "research", "VF_EMBEDDED_WORKER": "0", "VF_SECURE_COOKIES": "1",
    "VF_MODEL_REGISTRY": "models/registry-app.yaml", "VF_DATABASE_URL": "sqlite:///./var/vf.db",
    "VF_STORAGE_DIR": "./var/audio", "VF_DEFAULT_RETENTION_H": "0", "VF_MAX_RETENTION_H": "1",
    "VF_ENCRYPTION_KEY": Fernet.generate_key().decode(),
}.items():
    os.environ.setdefault(name, value)

from vf.serve.app import create_app  # noqa: E402
from vf.serve.db import make_session_factory  # noqa: E402
from vf.serve.runtime import ModelRuntime  # noqa: E402
from vf.serve.settings import Settings  # noqa: E402
from vf.serve.validation import UploadError, decode_upload  # noqa: E402

SETTINGS = Settings()
RUNTIME = ModelRuntime(SETTINGS.model_registry, profile=SETTINGS.profile)
MODEL_LABELS = {"fusion_concat_robust": "Fusion model (decides)",
                "wavlm_frozen_mlp_robust": "WavLM model (second opinion)"}

VERDICTS = {
    "likely_synthetic": ("Likely synthetic", "The voice looks computer-generated."),
    "likely_genuine": ("Likely real", "The voice looks like a real recording of a person."),
    "inconclusive": ("Inconclusive", "The models cannot give a clear answer for this recording."),
}
REASONS = {
    "unusable_audio": "The audio is too short, silent or too damaged to judge.",
    "out_of_distribution": "The recording is unlike anything the models were trained on.",
    "model_disagreement": "The two models disagree.",
    "abstention_band": "The score is in the uncertain middle range.",
    "primary_model": "Decided by the fusion model.",
}

WARNING = """
**Research tool: it makes mistakes, so do not treat a result as proof.**
On real-world recordings it never trained on (In-the-Wild, 30,914 clips) it is wrong about 1 time in 5:
it calls about 28 % of real voices synthetic and about 15 % of synthetic voices real.
Phone calls, noisy rooms, music and new voice generators are where it fails most.
"""

PRIVACY = """
Your recording is analysed on this server and deleted as soon as the analysis starts. A file you upload
but do not analyse is deleted within 20 minutes. Nothing is kept or used for training.
Only upload or record audio you have the right to share.
"""


def analyse(path: str | None, consent: bool) -> tuple[str, list[list[str]], str]:
    if not consent:
        raise gr.Error("Please tick the box to confirm you have the right to submit this recording.")
    if not path:
        raise gr.Error("Upload a recording or record one with the microphone first.")
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        raise gr.Error("That recording was already analysed and deleted. Upload or record it again.") from None
    finally:
        Path(path).unlink(missing_ok=True)
    try:
        meta, wave = decode_upload(data, SETTINGS)
    except UploadError as exc:
        raise gr.Error(exc.message) from None
    del data
    result = RUNTIME.analyze(wave, meta.sample_rate, None, explain=False)

    title, meaning = VERDICTS.get(result["assessment"], (result["assessment"], ""))
    score = result["calibrated_score"]
    lines = [f"## {title}", meaning, "",
             f"Chance that the voice is synthetic, according to the fusion model: **{score:.0%}**"]
    reasons = [REASONS[r] for r in result["reasons"] if r in REASONS]
    if reasons:
        lines += ["", "Why: " + " ".join(reasons)]
    if result["input_quality_warnings"]:
        lines += ["", "Audio warnings: " + "; ".join(str(w) for w in result["input_quality_warnings"])]

    table = [[MODEL_LABELS.get(a["model_name"], a["model_name"]),
              VERDICTS.get(a["assessment"], (a["assessment"], ""))[0], f"{a['score']:.0%}"]
             for a in result["model_assessments"]]
    details = f"Length {meta.duration_s:.1f} s, analysed in {result['processing_ms'] / 1000:.1f} s."
    return "\n".join(lines), table, details


if spaces is not None:
    # ZeroGPU Spaces must declare at least one GPU function. Analysis runs on CPU, so visitors never use up
    # a GPU quota and this function is never called.
    @spaces.GPU(duration=1)
    def _gpu_placeholder() -> None:
        return None


with gr.Blocks(title="VoiceForensics", delete_cache=(600, 600)) as demo:
    gr.Markdown("# VoiceForensics\nEstimates whether a speech recording is a real voice or computer-generated.")
    gr.Markdown(WARNING)
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                             label="Speech recording (WAV, MP3 or FLAC, 1 s to 2 min, up to 20 MB)")
            consent = gr.Checkbox(label="I have the right to submit this recording, and I understand the "
                                        "result is a research estimate, not proof.")
            button = gr.Button("Analyse", variant="primary")
            gr.Markdown(PRIVACY)
        with gr.Column():
            verdict = gr.Markdown()
            models = gr.Dataframe(headers=["Model", "Verdict", "Synthetic score"], interactive=False,
                                  label="Each model's answer")
            details = gr.Markdown()
    button.click(analyse, [audio, consent], [verdict, models, details], concurrency_limit=2)


def keep_worker_running() -> None:
    """Run the analysis worker as its own process, and start it again if it ever stops."""
    env = {**os.environ, "PYTHONPATH": str(HERE / "src")}
    while True:
        code = subprocess.run([sys.executable, "-m", "vf.cli", "worker", "--poll", "0.5"], env=env).returncode
        print(f"The analysis worker stopped (code {code}). Starting it again.", flush=True)
        time.sleep(3)


def api_routes() -> Mount:
    api = create_app(SETTINGS, RUNTIME)

    async def without_prefix(scope, receive, send):
        # Mount records "/v1" as already handled, but the API's own routes start with /v1.
        await api({**scope, "root_path": ""}, receive, send)

    return Mount("/v1", app=without_prefix)


if __name__ == "__main__":
    make_session_factory(SETTINGS.database_url)  # creates or upgrades the database
    threading.Thread(target=keep_worker_running, daemon=True).start()
    server, _, _ = demo.queue(max_size=20).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"), ssr_mode=False, prevent_thread_lock=True)
    server.router.routes.insert(0, api_routes())  # before Gradio's own catch-all routes
    demo.block_thread()
