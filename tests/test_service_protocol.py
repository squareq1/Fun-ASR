import unittest

from service_protocol import (
    build_mode_set_event,
    build_result_payload,
    build_started_event,
    build_stopped_event,
)


class ServiceProtocolTest(unittest.TestCase):
    def test_started_and_stopped_events_include_mode(self):
        self.assertEqual({"event": "started", "mode": "streaming"}, build_started_event("streaming"))
        self.assertEqual(
            {"event": "stopped", "mode": "non_streaming", "finished": True},
            build_stopped_event("non_streaming"),
        )

    def test_mode_set_event(self):
        self.assertEqual({"event": "mode_set", "mode": "streaming"}, build_mode_set_event("streaming"))

    def test_result_payload_contains_protocol_fields(self):
        payload = build_result_payload(
            sentences=[{"text": "你好", "start": 0, "end": 1000}],
            partial="世界",
            partial_start_ms=1000,
            duration_ms=1500,
            is_final=False,
            transport="websocket",
            mode="streaming",
        )

        self.assertEqual("result", payload["event"])
        self.assertEqual("partial", payload["message_type"])
        self.assertEqual("websocket", payload["transport"])
        self.assertEqual("streaming", payload["mode"])
        self.assertEqual("你好 世界", payload["text"])
        self.assertEqual(payload["sentences"], payload["segments"])


class TranscribeFileAndAudioTest(unittest.TestCase):
    def test_transcribe_file_flushes_vad_splits_turns_and_skips_none_spk(self):
        import numpy as np
        from serve_realtime_ws import RealtimeASRSession

        class _FakeVAD:
            def __init__(self):
                self.current_speech_start = None
                self.final_flags = []

            def reset(self):
                self.current_speech_start = None
                self.final_flags = []

            def feed(self, chunk, is_final=False):
                self.final_flags.append(is_final)
                if is_final:
                    return [[0, 2000], [2500, 3000]]
                return []

        class _FakeTracker:
            def reset(self):
                pass

            def diarize_file(self, audio, segments, sample_rate):
                # First VAD seg has 2 speakers; second VAD seg has no turn (speaker=None)
                return [[0.0, 1.0, 7], [1.0, 2.0, 3]]

        session = RealtimeASRSession(None, {}, _FakeVAD(), spk_tracker=_FakeTracker(), sample_rate=16000)
        session._decode_segment = lambda seg: f"seg:{seg[0]}-{seg[1]}"
        pcm_chunks = [np.zeros(1600, dtype=np.int16).tobytes() for _ in range(30)]

        sentences = session.transcribe_file(pcm_chunks)

        self.assertTrue(session.vad.final_flags[-1])
        self.assertEqual(
            [
                {"text": "seg:0-1000", "start": 0, "end": 1000, "spk": 0},
                {"text": "seg:1000-2000", "start": 1000, "end": 2000, "spk": 1},
                {"text": "seg:2500-3000", "start": 2500, "end": 3000},
            ],
            sentences,
        )

    def test_ws_non_streaming_defers_to_transcribe_file(self):
        import numpy as np
        from serve_realtime_ws import RealtimeASRSession

        class _FailIfCalledVAD:
            current_speech_start = None

            def reset(self):
                pass

            def feed(self, chunk, is_final=False):
                return [[0, 1000]] if is_final else []

        class _FakeTracker:
            def reset(self):
                pass

            def diarize_file(self, audio, segments, sample_rate):
                return [[0.0, 1.0, 0]]

        session = RealtimeASRSession(
            None, {}, _FailIfCalledVAD(), spk_tracker=_FakeTracker(), response_mode="non_streaming"
        )
        session._decode_segment = lambda seg: "你好"
        pcm = (np.zeros(16000, dtype=np.int16)).tobytes()
        session.add_audio(pcm)
        self.assertEqual([], session.locked_sentences)

        res = session.decode(is_final=True)
        self.assertEqual(1, len(res["sentences"]))
        self.assertEqual(0, res["sentences"][0]["spk"])
        self.assertEqual("non_streaming", res["mode"])

    def test_stereo_pcm_wav_mixes_both_channels(self):
        import tempfile
        import wave
        from pathlib import Path
        import numpy as np
        from audio_utils import load_audio_array

        # Left channel silent, right channel non-zero -> mean must preserve right channel
        frames = np.zeros((1600, 2), dtype=np.int16)
        frames[:, 1] = 10000
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
            wav_path = Path(handle.name)
        try:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(frames.tobytes())
            loaded = load_audio_array(wav_path)
            self.assertAlmostEqual(float(loaded.mean()), 5000.0 / 32768.0, places=3)
        finally:
            wav_path.unlink(missing_ok=True)
