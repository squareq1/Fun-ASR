from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio


SAMPLE_RATE = 16000


def load_audio_array(file_path: str | Path) -> np.ndarray:
    """将上传音频解码为 16 kHz 单声道采样。"""
    path = Path(file_path)
    if path.suffix.lower() == ".wav":
        try:
            return _load_wav_with_stdlib(path)
        except (wave.Error, EOFError):
            pass
    return _load_with_ffmpeg(path)


def _load_with_ffmpeg(path: Path) -> np.ndarray:
    try:
        decoded = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error",
                "-protocol_whitelist", "file,pipe",
                "-format_whitelist", "wav,mp3,mov,aac,flac,ogg,matroska,webm,amr,aiff",
                "-i", str(path), "-map", "0:a:0",
                "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("FFmpeg 无法解码上传的音频") from exc
    if not decoded.stdout:
        raise RuntimeError("上传文件没有可用的音频采样")
    return np.frombuffer(decoded.stdout, dtype="<f4")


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
        raise wave.Error(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    waveform = torch.from_numpy(audio).unsqueeze(0)
    return _normalize_waveform_tensor(waveform, sample_rate)


def _normalize_waveform_tensor(waveform: torch.Tensor, sample_rate: int) -> np.ndarray:
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    return waveform.squeeze(0).numpy().astype(np.float32)


def iter_pcm_chunks(audio: np.ndarray, chunk_duration_ms: int = 100) -> list[bytes]:
    chunk_samples = int(SAMPLE_RATE * chunk_duration_ms / 1000)
    int16 = (audio * 32768).clip(-32768, 32767).astype(np.int16)
    return [int16[i : i + chunk_samples].tobytes() for i in range(0, len(int16), chunk_samples)]


def duration_ms(audio: np.ndarray) -> int:
    return int(len(audio) * 1000 / SAMPLE_RATE)
