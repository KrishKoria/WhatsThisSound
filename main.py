"""Inference endpoint for What's This Sound.

POST {"data": <base64 wav>}                 full response for the original app
POST {"data": <base64 wav>, "mode": "lite"} top-3 + a small spectrogram, for krishkoria.com
POST {"mode": "warm"}                        starts a container, classifies nothing

Runs on CPU: one 5s clip through this CNN takes well under a second, and a
CPU container costs a fraction of an A10G for a portfolio's traffic.
"""

import base64
import io

import modal

app = modal.App("WhatsThisSound")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["libsndfile1"])
    .uv_pip_install(requirements=["requirements.txt"])
    .add_local_python_source("model", "audio")
)

model_volume = modal.Volume.from_name("esc-model")

# Heavy imports exist only inside the container; locally `modal deploy`
# just needs to read the app definition.
with image.imports():
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    from audio import QUIET_DBFS, SAMPLE_RATE, UNSURE_BELOW, LogMel, rms_dbfs, windows
    from model import AudioCNN

MAX_SECONDS = 12  # anything longer is trimmed, not rejected


def _downsample(spec, rows: int = 32, cols: int = 64) -> list[list[float]]:
    """Averages a [mels, frames] spectrogram down to a small grid for display."""
    r = np.array_split(spec, rows, axis=0)
    grid = np.stack([np.stack([c.mean() for c in np.array_split(band, cols, axis=1)]) for band in r])
    lo, hi = float(grid.min()), float(grid.max())
    return np.round((grid - lo) / (hi - lo + 1e-6), 3).tolist()


@app.cls(
    image=image,
    volumes={"/models": model_volume},
    cpu=2.0,
    memory=2048,
    scaledown_window=300,
)
class AudioClassifier:
    @modal.enter()
    def load(self):
        ckpt = torch.load("/models/best_model.pth", map_location="cpu")
        self.classes = ckpt["classes"]
        self.model = AudioCNN(num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.to_mel = LogMel()
        torch.set_num_threads(2)

    @modal.fastapi_endpoint(method="POST")
    def inference(self, request: dict):
        # Body: {"data": <base64 wav>, "mode": "full" | "lite" | "warm"}
        mode = request.get("mode", "full")
        if mode not in ("full", "lite", "warm"):
            mode = "full"
        data = request.get("data")
        if mode == "warm" or not isinstance(data, str) or not data:
            return {"status": "warm"}

        audio, sr = sf.read(io.BytesIO(base64.b64decode(data)), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio[: MAX_SECONDS * sr]
        if sr != SAMPLE_RATE:
            audio = AF.resample(torch.from_numpy(audio), sr, SAMPLE_RATE).numpy()

        if mode == "lite" and rms_dbfs(audio) < QUIET_DBFS:
            return {"status": "quiet"}

        wave = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
        specs = torch.stack([self.to_mel(w) for w in windows(wave)])

        with torch.no_grad():
            if mode == "lite":
                logits = self.model(specs).mean(dim=0)
                feature_maps = None
            else:
                logits, feature_maps = self.model(specs[:1], return_feature_maps=True)
                logits = logits[0]

        probs = torch.softmax(torch.nan_to_num(logits), dim=0)
        top_p, top_i = torch.topk(probs, 3)
        guesses = [
            {"label": self.classes[i.item()], "confidence": round(p.item(), 4)}
            for p, i in zip(top_p, top_i)
        ]

        if mode == "lite":
            return {
                "status": "unsure" if guesses[0]["confidence"] < UNSURE_BELOW else "ok",
                "guesses": guesses,
                "spectrogram": _downsample(specs[0, 0].numpy()),
            }

        # Full mode keeps the original app's response shape.
        viz = {}
        for name, tensor in (feature_maps or {}).items():
            if tensor.dim() == 4:
                arr = np.nan_to_num(tensor.mean(dim=1).squeeze(0).numpy())
                viz[name] = {"shape": list(arr.shape), "values": arr.tolist()}
        spec = np.nan_to_num(specs[0, 0].numpy())
        step = max(1, len(audio) // 8000)
        return {
            "predictions": [{"class": g["label"], "confidence": g["confidence"]} for g in guesses],
            "visualization": viz,
            "input_spectrogram": {"shape": list(spec.shape), "values": spec.tolist()},
            "waveform": {
                "values": audio[::step].tolist(),
                "sample_rate": SAMPLE_RATE,
                "duration": len(audio) / SAMPLE_RATE,
            },
        }
