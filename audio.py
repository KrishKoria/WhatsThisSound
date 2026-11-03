"""Audio preprocessing shared by training and inference.

Both sides must turn a waveform into exactly the same spectrogram, so this is
the only place that defines it.
"""

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torchaudio.functional as AF
import torchaudio.transforms as T

SAMPLE_RATE = 44100
CLIP_SECONDS = 5
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

# Inference guards.
QUIET_DBFS = -50.0  # RMS below this is "too quiet"
UNSURE_BELOW = 0.35  # top-1 probability below this is "not sure"


class LogMel(nn.Module):
    """Waveform [1, samples] -> normalised log-mel [1, 128, frames]."""

    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=2048,
            hop_length=512,
            n_mels=128,
            f_min=0,
            f_max=11025,
        )
        self.db = T.AmplitudeToDB(top_db=80)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        spec = self.db(self.mel(wave))
        # Per-clip normalisation makes the model indifferent to mic gain.
        return (spec - spec.mean()) / (spec.std() + 1e-6)


def fit_length(wave: torch.Tensor, samples: int = CLIP_SAMPLES) -> torch.Tensor:
    """Pads with silence or centre-crops [1, n] to exactly `samples`."""
    n = wave.shape[-1]
    if n == samples:
        return wave
    if n > samples:
        start = (n - samples) // 2
        return wave[..., start : start + samples]
    return torch.nn.functional.pad(wave, (0, samples - n))


def windows(wave: torch.Tensor, hop_seconds: float = 2.5) -> list[torch.Tensor]:
    """Splits a clip into 5s windows; short clips become one padded window."""
    n = wave.shape[-1]
    if n <= CLIP_SAMPLES:
        return [fit_length(wave)]
    hop = int(hop_seconds * SAMPLE_RATE)
    starts = list(range(0, n - CLIP_SAMPLES + 1, hop))
    if starts[-1] + CLIP_SAMPLES < n:
        starts.append(n - CLIP_SAMPLES)
    return [wave[..., s : s + CLIP_SAMPLES] for s in starts]


def rms_dbfs(wave: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wave)) + 1e-12))
    return 20 * math.log10(rms)


def _coloured_noise(samples: int) -> torch.Tensor:
    """White or pink-ish noise, the hiss and hum of a laptop room."""
    white = torch.randn(1, samples)
    if random.random() < 0.5:
        return white
    spectrum = torch.fft.rfft(white)
    freqs = torch.arange(spectrum.shape[-1]).clamp(min=1)
    return torch.fft.irfft(spectrum / freqs.sqrt(), n=samples)


def augment(wave: torch.Tensor) -> torch.Tensor:
    """Makes clean ESC-50 clips sound like a laptop mic in a real room."""
    # Gain: quiet and loud rooms, ±12 dB.
    wave = wave * 10 ** (random.uniform(-12, 12) / 20)

    # Time shift: the sound rarely starts on the first sample.
    wave = torch.roll(wave, random.randint(-SAMPLE_RATE // 2, SAMPLE_RATE // 2), dims=-1)

    # A cheap mic: weak lows and highs.
    if random.random() < 0.7:
        wave = AF.highpass_biquad(wave, SAMPLE_RATE, random.uniform(80, 300))
        wave = AF.lowpass_biquad(wave, SAMPLE_RATE, random.uniform(4000, 9000))

    # Background noise at 5–30 dB SNR.
    if random.random() < 0.8:
        noise = _coloured_noise(wave.shape[-1])
        snr_db = random.uniform(5, 30)
        signal_power = wave.pow(2).mean().clamp(min=1e-10)
        noise_power = noise.pow(2).mean().clamp(min=1e-10)
        scale = torch.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
        wave = wave + noise * scale

    return wave.clamp(-1, 1)
