#!/usr/bin/env python3
"""Fun-ASR-Nano HTTP service with streaming and non-streaming endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from audio_utils import duration_ms, iter_pcm_chunks, load_audio_array
from service_protocol import build_error_event, build_result_payload
from serve_realtime_ws import create_session, handle_client, load_models, logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fun-ASR-Nano HTTP Service")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10096)
    parser.add_argument("--model", type=str, default="FunAudioLLM/Fun-ASR-Nano-2512")
    parser.add_argument("--hub", type=str, default="ms", choices=["ms", "hf"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--language", type=str, default="中文")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--decode-interval", type=float, default=0.48)
    parser.add_argument("--hotword-file", type=str, default="热词列表")
    return parser


def parse_hotwords(raw_hotwords: str) -> list[str]:
    return [word.strip() for word in str(raw_hotwords or "").split(",") if word.strip()]


def build_app(args) -> FastAPI:
    app = FastAPI(title="Fun-ASR HTTP Service", version="0.1.0")
    infer_lock = asyncio.Lock()

    @app.on_event("startup")
    async def startup() -> None:
        load_models(args)
        logger.info("HTTP service ready on http://%s:%s", args.host, args.port)

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "healthy",
            "service": "fun-asr-http",
            "supports": {
                "http_non_streaming": True,
                "http_streaming": True,
                "websocket_streaming": True,
                "websocket_non_streaming": True,
            },
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()

        class _FastAPIWebSocketAdapter:
            def __init__(self, inner: WebSocket):
                self._inner = inner
                self.remote_address = (
                    getattr(inner.client, "host", "unknown"),
                    getattr(inner.client, "port", 0),
                )

            async def send(self, data: str):
                await self._inner.send_text(data)

            async def recv(self):
                message = await self._inner.receive()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if message.get("bytes") is not None:
                    return message["bytes"]
                return message.get("text") or ""

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return await self.recv()
                except WebSocketDisconnect as exc:
                    raise StopAsyncIteration from exc

        adapter = _FastAPIWebSocketAdapter(websocket)
        try:
            await handle_client(adapter, args)
        except WebSocketDisconnect:
            logger.info("Client disconnected")

    @app.post("/recognize")
    async def recognize(
        file: UploadFile = File(...),
        language: str = Form(default="中文"),
        hotwords: str = Form(default=""),
    ):
        try:
            session = create_session(args)
            session.asr_kwargs = dict(session.asr_kwargs)
            session.asr_kwargs["language"] = language or args.language
            session.asr_kwargs["hotwords"] = parse_hotwords(hotwords)
            _audio, pcm_chunks, audio_total_ms = await _load_upload_to_chunks(file)
            async with infer_lock:
                sentences = await asyncio.to_thread(session.transcribe_file, pcm_chunks)

            result = build_result_payload(
                sentences=sentences,
                partial="",
                partial_start_ms=0,
                duration_ms=audio_total_ms,
                is_final=True,
                transport="http",
                mode="non_streaming",
            )
            return JSONResponse(result)
        except Exception as exc:
            logger.error("HTTP recognize failed: %s", exc, exc_info=True)
            return JSONResponse(build_error_event(str(exc), code="http_recognize_failed"), status_code=500)

    @app.post("/recognize/stream")
    async def recognize_stream(
        file: UploadFile = File(...),
        language: str = Form(default="中文"),
        hotwords: str = Form(default=""),
    ):
        try:
            session = create_session(args)
            session.set_response_mode("streaming")
            session.asr_kwargs = dict(session.asr_kwargs)
            session.asr_kwargs["language"] = language or args.language
            session.asr_kwargs["hotwords"] = parse_hotwords(hotwords)
            _audio, pcm_chunks, audio_total_ms = await _load_upload_to_chunks(file)

            async def event_stream():
                try:
                    session.reset()
                    session.is_active = True
                    for chunk in pcm_chunks:
                        async with infer_lock:
                            await asyncio.to_thread(session.add_audio, chunk)
                            raw_partial = (
                                await asyncio.to_thread(session.decode, False)
                                if session.should_decode()
                                else None
                            )
                        if raw_partial is not None:
                            payload = build_result_payload(
                                sentences=raw_partial.get("sentences"),
                                partial=raw_partial.get("partial", ""),
                                partial_start_ms=raw_partial.get("partial_start_ms", 0),
                                duration_ms=raw_partial.get("duration_ms", 0),
                                is_final=False,
                                transport="http",
                                mode="streaming",
                            )
                            yield json.dumps(payload, ensure_ascii=False) + "\n"
                            await asyncio.sleep(0)
                    async with infer_lock:
                        raw_final = await asyncio.to_thread(session.decode, True)
                    final_payload = build_result_payload(
                        sentences=raw_final.get("sentences"),
                        partial=raw_final.get("partial", ""),
                        partial_start_ms=raw_final.get("partial_start_ms", 0),
                        duration_ms=audio_total_ms,
                        is_final=True,
                        transport="http",
                        mode="streaming",
                    )
                    yield json.dumps(final_payload, ensure_ascii=False) + "\n"
                except Exception as exc:
                    logger.error("HTTP recognize/stream failed: %s", exc, exc_info=True)
                    yield json.dumps(build_error_event(str(exc), code="http_stream_failed"), ensure_ascii=False) + "\n"

            return StreamingResponse(event_stream(), media_type="application/x-ndjson")
        except Exception as exc:
            logger.error("HTTP stream setup failed: %s", exc, exc_info=True)
            return JSONResponse(build_error_event(str(exc), code="http_stream_setup_failed"), status_code=500)

    return app


async def _load_upload_to_chunks(file: UploadFile):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        temp_path = Path(handle.name)
        handle.write(await file.read())
    try:
        audio = await asyncio.to_thread(load_audio_array, temp_path)
        chunks = await asyncio.to_thread(iter_pcm_chunks, audio)
        return audio, chunks, duration_ms(audio)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    args = build_parser().parse_args()
    uvicorn.run(build_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
