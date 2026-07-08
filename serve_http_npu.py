#!/usr/bin/env python3
"""Fun-ASR-Nano HTTP service for Ascend NPU.

This entrypoint keeps the existing CUDA/vLLM server untouched and exposes a
simple upload-and-recognize API that runs the direct FunASRNano inference path
on `npu:0` by default.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from audio_utils import duration_ms, load_audio_array
from service_protocol import build_error_event, build_result_payload

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


MODEL = None
MODEL_KWARGS: dict = {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fun-ASR-Nano HTTP Service for Ascend NPU")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10096)
    parser.add_argument("--model", type=str, default="FunAudioLLM/Fun-ASR-Nano-2512")
    parser.add_argument("--hub", type=str, default="ms", choices=["ms", "hf"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--language", type=str, default="中文")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--itn", action="store_true", help="Enable inverse text normalization")
    parser.add_argument("--no-itn", action="store_true", help="Disable inverse text normalization")
    return parser


def parse_hotwords(raw_hotwords: str) -> list[str]:
    return [word.strip() for word in str(raw_hotwords or "").split(",") if word.strip()]


def load_model(args) -> None:
    global MODEL, MODEL_KWARGS
    if MODEL is not None:
        return

    try:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
    except Exception:
        pass

    from model import FunASRNano

    resolved_device = resolve_device(args)
    args.device = resolved_device
    print(f"Loading Fun-ASR model on {resolved_device}: {args.model}")
    model, kwargs = FunASRNano.from_pretrained(
        model=args.model,
        device=resolved_device,
        hub=args.hub,
    )
    model.eval()

    kwargs = dict(kwargs)
    kwargs["device"] = resolved_device
    if args.dtype != "auto":
        kwargs["bf16"] = args.dtype == "bf16"
        kwargs["fp16"] = args.dtype == "fp16"
        kwargs["llm_dtype"] = args.dtype

    MODEL = model
    MODEL_KWARGS = kwargs
    print("Model ready")


def build_app(args) -> FastAPI:
    app = FastAPI(title="Fun-ASR NPU HTTP Service", version="0.1.0")

    @app.on_event("startup")
    async def startup() -> None:
        load_model(args)

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "healthy",
            "service": "fun-asr-http-npu",
            "device": args.device,
            "supports": {
                "http_non_streaming": True,
                "websocket_streaming": False,
                "vllm": False,
            },
        }

    @app.post("/recognize")
    async def recognize(
        file: UploadFile = File(...),
        language: str = Form(default="中文"),
        hotwords: str = Form(default=""),
        itn: bool | None = Form(default=None),
    ):
        wav_path = None
        try:
            wav_path, audio_duration_ms = await _load_upload_to_tempfile(file)
            try:
                request_kwargs = dict(MODEL_KWARGS)
                request_kwargs["language"] = language or args.language
                request_kwargs["hotwords"] = parse_hotwords(hotwords)
                request_kwargs["itn"] = resolve_itn(args, itn)

                result = MODEL.inference(data_in=[str(wav_path)], **request_kwargs)
                text = _extract_text(result)
                payload = build_result_payload(
                    sentences=[{"text": text, "start": 0, "end": audio_duration_ms}] if text else [],
                    partial="",
                    partial_start_ms=0,
                    duration_ms=audio_duration_ms,
                    is_final=True,
                    transport="http",
                    mode="non_streaming",
                )
                return JSONResponse(payload)
            finally:
                if wav_path is not None:
                    wav_path.unlink(missing_ok=True)
        except Exception as exc:
            return JSONResponse(
                build_error_event(str(exc), code="http_recognize_failed"),
                status_code=500,
            )

    return app


async def _load_upload_to_tempfile(file: UploadFile) -> tuple[Path, int]:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        temp_path = Path(handle.name)
        handle.write(await file.read())
    try:
        audio = load_audio_array(temp_path)
        return temp_path, duration_ms(audio)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _extract_text(result) -> str:
    if not result:
        return ""
    first = result[0]
    if isinstance(first, list):
        first = first[0] if first else {}
    if isinstance(first, dict):
        return str(first.get("text") or "").strip()
    return str(first or "").strip()


def resolve_itn(args, request_itn: bool | None) -> bool:
    if args.no_itn:
        return False
    if args.itn:
        return True
    if request_itn is not None:
        return request_itn
    return True


def resolve_device(args) -> str:
    if args.device:
        return args.device
    if torch.cuda.is_available():
        return f"cuda:{args.device_id}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = build_parser().parse_args()
    load_model(args)
    uvicorn.run(build_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
