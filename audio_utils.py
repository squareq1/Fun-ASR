from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio


SAMPLE_RATE = 16000


def load_audio_array(file_path: str | Path) -> np.ndarray:
    path = Path(file_path)
    if path.suffix.lower() == ".wav":
        return _load_wav_with_stdlib(path)

    try:
        waveform, sample_rate = torchaudio.load(str(path))
    except Exception as exc:  # pragma: no cover - non-wav fallback path
        raise RuntimeError(
            f"Unable to load audio file {path}. "
            "For non-wav files, install the required torchaudio/torchcodec stack."
        ) from exc

    return _normalize_waveform_tensor(waveform, sample_rate)


def _load_wav_with_stdlib(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw = wav_file.readframes(frame_count)

    if sample_width == 1:
        audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels)[:, 0]

    waveform = torch.from_numpy(audio).unsqueeze(0)
    return _normalize_waveform_tensor(waveform, sample_rate)


def _normalize_waveform_tensor(waveform: torch.Tensor, sample_rate: int) -> np.ndarray:
    if waveform.shape[0] > 1:
        waveform = waveform[:1]
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    return waveform.squeeze(0).numpy().astype(np.float32)


def iter_pcm_chunks(audio: np.ndarray, chunk_duration_ms: int = 100) -> list[bytes]:
    chunk_samples = int(SAMPLE_RATE * chunk_duration_ms / 1000)
    int16 = (audio * 32768).clip(-32768, 32767).astype(np.int16)
    return [int16[i : i + chunk_samples].tobytes() for i in range(0, len(int16), chunk_samples)]


def duration_ms(audio: np.ndarray) -> int:
    return int(len(audio) * 1000 / SAMPLE_RATE)
