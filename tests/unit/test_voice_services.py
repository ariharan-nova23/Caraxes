import io
import subprocess
import threading
import wave

import numpy as np
import pytest
import sounddevice as sd

from caraxes.config import Settings, TTSBackend
from caraxes.speech.errors import (
    MicrophoneUnavailableError,
    SpeechModelUnavailableError,
    SpeechSynthesisError,
    TranscriptionError,
)
from caraxes.speech.microphone import RollingAudioBuffer, SoundDeviceMicrophone
from caraxes.speech import piper, sapi, transcriber, vad
from caraxes.speech.piper import PiperSynthesizer, SoundDevicePlayback
from caraxes.speech.sapi import WindowsSapiSynthesizer
from caraxes.speech.transcriber import FasterWhisperTranscriber
from caraxes.speech.tts import FallbackSynthesizer, create_synthesizer
from caraxes.speech.vad import SileroVadDetector, VAD_CONTEXT_SAMPLES, VAD_FRAME_SAMPLES
from caraxes.speech.wake_word import VadWhisperWakeWordDetector, matches_wake_phrase
from caraxes.speech.worker import VoiceWorker


class MockInputStream:
    def __init__(self, *, callback, stop_event, include_audio=True, **kwargs):
        self.callback = callback
        self.stop_event = stop_event
        self.include_audio = include_audio
        self.kwargs = kwargs

    def __enter__(self):
        if self.include_audio:
            self.callback(
                np.ones((8, 1), dtype=np.float32),
                8,
                None,
                None,
            )
        self.stop_event.set()
        return self

    def __exit__(self, *args):
        return False


def test_microphone_captures_audio_in_memory_and_uses_mono_16khz(monkeypatch):
    stop_event = threading.Event()
    stream_args = {}

    def input_stream(**kwargs):
        stream_args.update(kwargs)
        return MockInputStream(stop_event=stop_event, **kwargs)

    monkeypatch.setattr(sd, "InputStream", input_stream)
    audio = SoundDeviceMicrophone().record_until_stopped(stop_event)

    assert audio.dtype == np.float32
    assert audio.shape == (8,)
    assert stream_args["samplerate"] == 16000
    assert stream_args["channels"] == 1
    assert stream_args["dtype"] == "float32"


def test_microphone_permission_or_device_errors_are_explained(monkeypatch):
    def unavailable(**kwargs):
        raise OSError("permission denied")

    monkeypatch.setattr(sd, "InputStream", unavailable)
    with pytest.raises(MicrophoneUnavailableError, match="Windows microphone privacy"):
        SoundDeviceMicrophone().record_until_stopped(threading.Event())


def test_faster_whisper_transcribes_using_configured_local_model(tmp_path, monkeypatch):
    model_path = tmp_path / "whisper-base"
    model_path.mkdir()
    settings = Settings(
        whisper_model_path=model_path,
        whisper_device="cpu",
        whisper_compute_type="int8",
    )
    calls = {}

    class MockWhisperModel:
        def __init__(self, path, **kwargs):
            calls["model"] = (path, kwargs)

        def transcribe(self, audio, **kwargs):
            calls["transcribe"] = (audio, kwargs)
            return iter(
                [
                    type("Segment", (), {"text": "  hello"})(),
                    type("Segment", (), {"text": "Caraxes"})(),
                ]
            ), object()

    monkeypatch.setattr(transcriber, "WhisperModel", MockWhisperModel)
    service = FasterWhisperTranscriber(settings)
    audio = np.ones(1600, dtype=np.float32)

    assert service.transcribe(audio) == "hello Caraxes"
    assert service.transcribe(audio) == "hello Caraxes"
    assert calls["model"][1] == {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "num_workers": 1,
    }
    assert calls["transcribe"][1] == {
        "beam_size": 1,
        "vad_filter": True,
        "without_timestamps": True,
    }


def test_missing_local_whisper_model_fails_without_downloading(monkeypatch):
    def unexpected_download(*args, **kwargs):
        raise AssertionError("Model downloads must be explicit.")

    monkeypatch.setattr(transcriber, "WhisperModel", unexpected_download)
    service = FasterWhisperTranscriber(Settings(whisper_model_path=None))
    with pytest.raises(SpeechModelUnavailableError, match="not installed"):
        service.transcribe(np.ones(100, dtype=np.float32))


def test_transcription_errors_are_sanitized(tmp_path, monkeypatch):
    model_path = tmp_path / "whisper"
    model_path.mkdir()

    class BrokenModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            raise RuntimeError("private recording data")

    monkeypatch.setattr(transcriber, "WhisperModel", BrokenModel)
    service = FasterWhisperTranscriber(Settings(whisper_model_path=model_path))
    with pytest.raises(TranscriptionError) as error:
        service.transcribe(np.ones(100, dtype=np.float32))
    assert "private recording data" not in str(error.value)


def test_piper_synthesizes_to_ephemeral_wave_memory(tmp_path, monkeypatch):
    voice_path = tmp_path / "voice.onnx"
    voice_path.touch()
    calls = []

    class MockVoice:
        def synthesize_wav(self, text, output):
            assert isinstance(output, wave.Wave_write)
            calls.append(text)
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(22050)
            output.writeframes(np.array([0, 16384, -16384], dtype=np.int16).tobytes())

    monkeypatch.setattr(piper.PiperVoice, "load", lambda path: MockVoice())
    synthesizer = PiperSynthesizer(Settings(piper_voice_path=voice_path))

    audio, sample_rate = synthesizer.synthesize("Hello from CARAXES")

    assert calls == ["Hello from CARAXES"]
    assert sample_rate == 22050
    assert np.allclose(audio, [0.0, 0.5, -0.5])


def test_missing_piper_voice_fails_clearly(caplog):
    with caplog.at_level("WARNING", logger="caraxes.speech.piper"):
        with pytest.raises(SpeechModelUnavailableError, match="Piper voice is not installed"):
            PiperSynthesizer(Settings(piper_voice_path=None)).synthesize("Hello")
    assert "missing or unavailable" in caplog.text


def test_piper_voice_load_errors_are_logged_and_wrapped(tmp_path, monkeypatch, caplog):
    voice_path = tmp_path / "voice.onnx"
    voice_path.touch()

    class CustomOnnxFailure(Exception):
        pass

    def broken_load(path):
        raise CustomOnnxFailure("invalid onnx header")

    monkeypatch.setattr(piper.PiperVoice, "load", broken_load)
    with caplog.at_level("ERROR", logger="caraxes.speech.piper"):
        with pytest.raises(SpeechModelUnavailableError, match="could not be loaded"):
            PiperSynthesizer(Settings(piper_voice_path=voice_path)).synthesize("Hello")
    assert "CustomOnnxFailure" in caplog.text
    assert "invalid onnx header" in caplog.text


def test_piper_synthesis_errors_are_reported(tmp_path, monkeypatch, caplog):
    voice_path = tmp_path / "voice.onnx"
    voice_path.touch()

    class BrokenVoice:
        def synthesize_wav(self, text, output):
            raise RuntimeError("broken synthesizer")

    monkeypatch.setattr(piper.PiperVoice, "load", lambda path: BrokenVoice())
    with caplog.at_level("ERROR", logger="caraxes.speech.piper"):
        with pytest.raises(SpeechSynthesisError) as error:
            PiperSynthesizer(Settings(piper_voice_path=voice_path)).synthesize(
                "private response text"
            )
    assert "private response text" not in str(error.value)
    assert "private response text" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert "broken synthesizer" in caplog.text


def test_piper_import_errors_are_logged_and_reported(tmp_path, monkeypatch, caplog):
    voice_path = tmp_path / "voice.onnx"
    voice_path.touch()

    class BlockedPhonemizerVoice:
        def synthesize_wav(self, text, output):
            raise ImportError("DLL load failed while importing espeakbridge")

    monkeypatch.setattr(piper.PiperVoice, "load", lambda path: BlockedPhonemizerVoice())
    with caplog.at_level("ERROR", logger="caraxes.speech.piper"):
        with pytest.raises(SpeechSynthesisError, match="Piper runtime dependency"):
            PiperSynthesizer(Settings(piper_voice_path=voice_path)).synthesize("secret text")
    assert "secret text" not in caplog.text
    assert "ImportError" in caplog.text
    assert "espeakbridge" in caplog.text


def test_piper_rejects_unsupported_wav_format(tmp_path, monkeypatch):
    voice_path = tmp_path / "voice.onnx"
    voice_path.touch()

    class StereoVoice:
        def synthesize_wav(self, text, output):
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(22050)
            output.writeframes(np.zeros(4, dtype=np.int16).tobytes())

    monkeypatch.setattr(piper.PiperVoice, "load", lambda path: StereoVoice())
    with pytest.raises(SpeechSynthesisError, match="unsupported audio format"):
        PiperSynthesizer(Settings(piper_voice_path=voice_path)).synthesize("Hello")


def test_sounddevice_playback_can_be_stopped(monkeypatch):
    calls = []
    monkeypatch.setattr(sd, "play", lambda *args, **kwargs: calls.append(("play", kwargs)))
    monkeypatch.setattr(sd, "stop", lambda **kwargs: calls.append(("stop", kwargs)))
    playback = SoundDevicePlayback()
    playback.play(np.array([], dtype=np.float32), 22050)
    assert calls == []
    playback.play(np.ones(10, dtype=np.float32), 22050)
    playback.stop()
    assert calls == [
        ("play", {"samplerate": 22050, "blocking": True}),
        ("stop", {"ignore_errors": True}),
    ]


def test_sounddevice_playback_errors_are_logged_and_wrapped(monkeypatch, caplog):
    def broken_play(*args, **kwargs):
        raise sd.PortAudioError("Invalid output device")

    monkeypatch.setattr(sd, "play", broken_play)
    with caplog.at_level("ERROR", logger="caraxes.speech.piper"):
        with pytest.raises(SpeechSynthesisError, match="Windows output device"):
            SoundDevicePlayback().play(np.ones(10, dtype=np.float32), 22050)
    assert "PortAudioError" in caplog.text
    assert "Invalid output device" in caplog.text


class BlockingMicrophone:
    def __init__(self, *, error=None):
        self.started = threading.Event()
        self.error = error

    def record_until_stopped(self, stop_event):
        self.started.set()
        stop_event.wait(3)
        if self.error is not None:
            raise self.error
        return np.ones(1600, dtype=np.float32)


class MockTranscriber:
    def __init__(self, *, error=None):
        self.error = error

    def transcribe(self, audio):
        if self.error is not None:
            raise self.error
        assert audio.size
        return "recognized locally"


class MockSynthesizer:
    def __init__(self, *, error=None):
        self.error = error

    def synthesize(self, text):
        if self.error is not None:
            raise self.error
        return np.ones(100, dtype=np.float32), 22050


class BlockingPlayback:
    def __init__(self):
        self.started = threading.Event()
        self.stopped = threading.Event()

    def play(self, audio, sample_rate):
        self.started.set()
        self.stopped.clear()
        self.stopped.wait(3)

    def stop(self):
        self.stopped.set()


def _voice_worker(
    microphone=None,
    transcriber_service=None,
    synthesizer=None,
    playback=None,
):
    playback = playback or BlockingPlayback()
    worker = VoiceWorker(
        microphone or BlockingMicrophone(),
        transcriber_service or MockTranscriber(),
        synthesizer or MockSynthesizer(),
        playback,
    )
    worker.start()
    return worker, playback


def _wait_worker_ready(qtbot, worker):
    qtbot.waitUntil(
        lambda: worker._loop is not None and worker._loop.is_running(),
        timeout=3000,
    )


def test_voice_worker_capture_transcription_and_error_signals(qtbot):
    microphone = BlockingMicrophone()
    worker, _ = _voice_worker(microphone=microphone)
    _wait_worker_ready(qtbot, worker)
    with qtbot.waitSignal(worker.transcription_ready, timeout=3000) as blocker:
        assert worker.start_listening()
        qtbot.waitUntil(microphone.started.is_set, timeout=3000)
        worker.stop_listening()
    assert blocker.args == ["recognized locally"]
    assert worker.shutdown()


def test_voice_worker_reports_microphone_and_transcription_errors(qtbot):
    microphone = BlockingMicrophone(
        error=MicrophoneUnavailableError("Microphone permission denied.")
    )
    worker, _ = _voice_worker(microphone=microphone)
    _wait_worker_ready(qtbot, worker)
    with qtbot.waitSignal(worker.voice_error, timeout=3000) as blocker:
        worker.start_listening()
        microphone.started.wait(1)
        worker.stop_listening()
    assert blocker.args == ["Microphone permission denied."]
    assert worker.shutdown()

    worker, _ = _voice_worker(
        transcriber_service=MockTranscriber(
            error=TranscriptionError("Local transcription failed.")
        )
    )
    _wait_worker_ready(qtbot, worker)
    with qtbot.waitSignal(worker.voice_error, timeout=3000) as blocker:
        worker.start_listening()
        qtbot.waitUntil(lambda: worker._record_stop is not None)
        worker.stop_listening()
    assert blocker.args == ["Local transcription failed."]
    assert worker.shutdown()


def test_voice_worker_stops_speech_and_cancels_active_capture(qtbot):
    microphone = BlockingMicrophone()
    playback = BlockingPlayback()
    worker, _ = _voice_worker(microphone=microphone, playback=playback)
    _wait_worker_ready(qtbot, worker)

    worker.speak("Speak locally")
    qtbot.waitUntil(playback.started.is_set, timeout=3000)
    worker.stop_speaking()
    qtbot.waitUntil(playback.stopped.is_set, timeout=3000)

    worker.start_listening()
    qtbot.waitUntil(microphone.started.is_set, timeout=3000)
    assert worker.shutdown()
    assert microphone.started.is_set()


def test_voice_worker_logs_unexpected_speech_failures_without_private_text(qtbot, caplog):
    worker, _ = _voice_worker(
        synthesizer=MockSynthesizer(error=AttributeError("missing wave writer"))
    )
    _wait_worker_ready(qtbot, worker)
    with caplog.at_level("ERROR", logger="caraxes.speech.worker"):
        with qtbot.waitSignal(worker.voice_error, timeout=3000) as blocker:
            assert worker.speak("secret spoken reply")
    assert blocker.args == [
        "Offline voice playback failed. Check your offline speech voice and audio output."
    ]
    assert "AttributeError" in caplog.text
    assert "missing wave writer" in caplog.text
    assert "secret spoken reply" not in caplog.text
    assert worker.shutdown()


def test_voice_worker_emits_speech_synthesis_error_directly(qtbot, caplog):
    worker, _ = _voice_worker(
        synthesizer=MockSynthesizer(
            error=SpeechSynthesisError("Offline speech synthesis failed.")
        )
    )
    _wait_worker_ready(qtbot, worker)
    with caplog.at_level("WARNING", logger="caraxes.speech.worker"):
        with qtbot.waitSignal(worker.voice_error, timeout=3000) as blocker:
            assert worker.speak("Hello")
    assert blocker.args == ["Offline speech synthesis failed."]
    assert "SpeechSynthesisError" in caplog.text
    assert worker.shutdown()


def _wav_bytes(samples: list[int], sample_rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.array(samples, dtype=np.int16).tobytes())
    return buf.getvalue()


class _FakePipe:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakePopen:
    def __init__(
        self,
        *,
        stdout=b"",
        stderr=b"",
        returncode=0,
        timeout_error=False,
        on_communicate=None,
    ):
        self.stdout_bytes = stdout
        self.stderr_bytes = stderr
        self.returncode = returncode
        self.timeout_error = timeout_error
        self.on_communicate = on_communicate
        self.stdin_input = None
        self.communicate_timeout = None
        self.killed = False
        self.waited = False
        self._completed = False
        self.stdin = _FakePipe()
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()

    def communicate(self, input=None, timeout=None):
        self.stdin_input = input
        self.communicate_timeout = timeout
        if self.on_communicate is not None:
            self.on_communicate(self)
        if self.timeout_error:
            raise subprocess.TimeoutExpired(cmd="powershell.exe", timeout=timeout or 1)
        self._completed = True
        return self.stdout_bytes, self.stderr_bytes

    def poll(self):
        return self.returncode if (self.killed or self._completed) else None

    def kill(self):
        self.killed = True
        self.returncode = 1

    def wait(self, timeout=None):
        self.waited = True
        return self.returncode


def test_windows_sapi_synthesizes_via_stdin_without_exposing_text(monkeypatch):
    monkeypatch.setattr(sapi.os, "name", "nt")
    launch_calls = []
    fake_proc = _FakePopen(stdout=_wav_bytes([0, 16384, -16384], sample_rate=22050))

    def fake_popen(cmd, **kwargs):
        launch_calls.append((cmd, kwargs))
        return fake_proc

    monkeypatch.setattr(sapi.subprocess, "Popen", fake_popen)
    synthesizer = WindowsSapiSynthesizer(timeout_seconds=12.0)

    audio, sample_rate = synthesizer.synthesize("Secret message — café")

    assert sample_rate == 22050
    assert np.allclose(audio, [0.0, 0.5, -0.5])
    cmd, kwargs = launch_calls[0]
    assert cmd[:3] == ["powershell.exe", "-NoProfile", "-NonInteractive"]
    assert "Secret message" not in " ".join(cmd)
    assert fake_proc.stdin_input == "Secret message — café".encode("utf-8")
    assert fake_proc.communicate_timeout == 12.0
    assert kwargs["stdin"] == subprocess.PIPE
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.PIPE
    assert fake_proc.stdin.closed and fake_proc.stdout.closed and fake_proc.stderr.closed


def test_windows_sapi_skips_blank_text_and_requires_windows(monkeypatch):
    monkeypatch.setattr(sapi.os, "name", "nt")
    monkeypatch.setattr(
        sapi.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not spawn")),
    )
    audio, sample_rate = WindowsSapiSynthesizer().synthesize("   ")
    assert audio.size == 0
    assert sample_rate == 22050

    monkeypatch.setattr(sapi.os, "name", "posix")
    with pytest.raises(SpeechSynthesisError, match="only supported on Windows"):
        WindowsSapiSynthesizer().synthesize("Hello")


def test_windows_sapi_timeout_cleanup_and_error_sanitization(monkeypatch, caplog):
    monkeypatch.setattr(sapi.os, "name", "nt")
    timed_out_proc = _FakePopen(timeout_error=True)
    monkeypatch.setattr(sapi.subprocess, "Popen", lambda *a, **kw: timed_out_proc)
    with caplog.at_level("WARNING", logger="caraxes.speech.sapi"):
        with pytest.raises(SpeechSynthesisError, match="timed out"):
            WindowsSapiSynthesizer(timeout_seconds=5.0).synthesize("private prompt")
    assert timed_out_proc.killed
    assert "private prompt" not in caplog.text

    failed_proc = _FakePopen(returncode=1, stderr=b"System.NullReferenceException\r\nstack")
    monkeypatch.setattr(sapi.subprocess, "Popen", lambda *a, **kw: failed_proc)
    caplog.clear()
    with caplog.at_level("WARNING", logger="caraxes.speech.sapi"):
        with pytest.raises(SpeechSynthesisError, match="Windows speech voices"):
            WindowsSapiSynthesizer().synthesize("private prompt")
    assert "System.NullReferenceException" in caplog.text
    assert "private prompt" not in caplog.text

    empty_proc = _FakePopen(returncode=0, stdout=b"")
    monkeypatch.setattr(sapi.subprocess, "Popen", lambda *a, **kw: empty_proc)
    with pytest.raises(SpeechSynthesisError, match="produced no audio"):
        WindowsSapiSynthesizer().synthesize("Hello")

    bad_wav_proc = _FakePopen(returncode=0, stdout=b"not-a-wav")
    monkeypatch.setattr(sapi.subprocess, "Popen", lambda *a, **kw: bad_wav_proc)
    with pytest.raises(SpeechSynthesisError, match="invalid audio"):
        WindowsSapiSynthesizer().synthesize("Hello")

    def spawn_error(*args, **kwargs):
        raise OSError("powershell missing")

    monkeypatch.setattr(sapi.subprocess, "Popen", spawn_error)
    with pytest.raises(SpeechSynthesisError, match="could not start"):
        WindowsSapiSynthesizer().synthesize("Hello")


def test_windows_sapi_cancel_terminates_active_subprocess(monkeypatch):
    monkeypatch.setattr(sapi.os, "name", "nt")
    synthesizer = WindowsSapiSynthesizer()

    def trigger_cancel(proc):
        synthesizer.cancel()

    proc = _FakePopen(on_communicate=trigger_cancel)
    monkeypatch.setattr(sapi.subprocess, "Popen", lambda *a, **kw: proc)

    audio, sample_rate = synthesizer.synthesize("Cancel me")

    assert proc.killed
    assert audio.size == 0
    assert sample_rate == 22050


def test_fallback_synthesizer_latches_sapi_on_piper_failure(caplog):
    primary_calls = []
    fallback_calls = []

    class Primary:
        def __init__(self, fail=True):
            self.fail = fail
            self.cancelled = False

        def synthesize(self, text):
            primary_calls.append(text)
            if self.fail:
                raise SpeechSynthesisError(
                    "Offline speech synthesis failed because a Piper runtime dependency could not be loaded."
                ) from ImportError("espeakbridge blocked")
            return np.array([0.25], dtype=np.float32), 22050

        def cancel(self):
            self.cancelled = True

    class Fallback:
        def __init__(self):
            self.cancelled = False

        def synthesize(self, text):
            fallback_calls.append(text)
            return np.array([0.5], dtype=np.float32), 22050

        def cancel(self):
            self.cancelled = True

    primary = Primary(fail=True)
    fallback = Fallback()
    synth = FallbackSynthesizer(primary, fallback)

    with caplog.at_level("WARNING", logger="caraxes.speech.tts"):
        audio1, sr1 = synth.synthesize("private reply one")
        audio2, sr2 = synth.synthesize("private reply two")

    assert np.allclose(audio1, [0.5]) and sr1 == 22050
    assert np.allclose(audio2, [0.5]) and sr2 == 22050
    assert primary_calls == ["private reply one"]
    assert fallback_calls == ["private reply one", "private reply two"]
    assert "ImportError" in caplog.text
    assert "falling back to Windows SAPI" in caplog.text
    assert "private reply" not in caplog.text

    synth.cancel()
    assert primary.cancelled and fallback.cancelled


def test_create_synthesizer_honors_backend_setting():
    piper_synth = create_synthesizer(Settings(tts_backend=TTSBackend.PIPER))
    sapi_synth = create_synthesizer(
        Settings(tts_backend=TTSBackend.SAPI, provider_timeout_seconds=15.0)
    )
    auto_synth = create_synthesizer(Settings(tts_backend=TTSBackend.AUTO))

    assert isinstance(piper_synth, PiperSynthesizer)
    assert isinstance(sapi_synth, WindowsSapiSynthesizer)
    assert sapi_synth.timeout_seconds == 15.0
    assert isinstance(auto_synth, FallbackSynthesizer)


def test_voice_worker_cancels_active_synthesizer_on_stop_speaking(qtbot):
    class BlockingSynthesizer:
        def __init__(self):
            self.started = threading.Event()
            self.cancelled = threading.Event()

        def synthesize(self, text):
            self.started.set()
            self.cancelled.wait(3)
            return np.empty(0, dtype=np.float32), 22050

        def cancel(self):
            self.cancelled.set()

    synth = BlockingSynthesizer()
    worker, _ = _voice_worker(synthesizer=synth)
    _wait_worker_ready(qtbot, worker)
    errors = []
    worker.voice_error.connect(errors.append)

    assert worker.speak("Long synthesis")
    qtbot.waitUntil(synth.started.is_set, timeout=3000)
    assert worker.stop_speaking()
    qtbot.waitUntil(synth.cancelled.is_set, timeout=3000)
    qtbot.waitUntil(lambda: worker._speech_task is None, timeout=3000)
    assert errors == []
    assert worker.shutdown()


def test_voice_worker_wake_word_is_disabled_by_default(qtbot):
    class NeverCalledWakeDetector:
        def wait_for_wake_word(self, stop_event):
            raise AssertionError("Wake detector must not start when wake_word_enabled=False")

    worker = VoiceWorker(
        BlockingMicrophone(),
        MockTranscriber(),
        MockSynthesizer(),
        BlockingPlayback(),
        wake_detector=NeverCalledWakeDetector(),
        wake_word_enabled=False,
    )
    worker.start()
    _wait_worker_ready(qtbot, worker)
    assert worker._wake_task is None
    assert worker.shutdown()

    with pytest.raises(ValueError, match="wake_detector is required"):
        VoiceWorker(
            BlockingMicrophone(),
            MockTranscriber(),
            MockSynthesizer(),
            BlockingPlayback(),
            wake_word_enabled=True,
        )


def test_voice_worker_wake_word_command_local_routing_tts_and_standby_resume(qtbot):
    import asyncio
    from caraxes.ai.conversation import ConversationManager
    from caraxes.ai.messages import ProviderReply
    from caraxes.ai.routing import AIRouter
    from caraxes.config import RoutingPreference

    class TrackingLocalProvider:
        name = "ollama"
        model = "qwen2.5:3b"

        def __init__(self):
            self.calls = []

        async def is_available(self):
            return True

        async def generate(self, messages):
            self.calls.append(messages)
            return ProviderReply(text="Local wake reply.", model="qwen2.5:3b")

    class TrackingCloudProvider:
        name = "openai"
        model = "gpt-4o-mini"

        def __init__(self):
            self.calls = []

        async def is_available(self):
            return True

        async def generate(self, messages):
            self.calls.append(messages)
            raise AssertionError("Wake-word transcripts must stay local-only")

    class ScriptedMic:
        def __init__(self):
            self.active_streams = 0
            self.max_concurrent_streams = 0
            self.utterance_calls = 0

        def record_until_stopped(self, stop_event):
            raise AssertionError("Auto-endpointed record_utterance should be used")

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2, vad_threshold=0.5):
            self.active_streams += 1
            self.max_concurrent_streams = max(
                self.max_concurrent_streams, self.active_streams
            )
            try:
                assert silence_seconds == 1.2
                assert vad_threshold == 0.5
                self.utterance_calls += 1
                return np.ones(1600, dtype=np.float32)
            finally:
                self.active_streams -= 1

    class ScriptedWakeDetector:
        def __init__(self, mic):
            self.mic = mic
            self.calls = 0
            self.second_standby_entered = threading.Event()

        def wait_for_wake_word(self, stop_event):
            self.mic.active_streams += 1
            self.mic.max_concurrent_streams = max(
                self.mic.max_concurrent_streams, self.mic.active_streams
            )
            try:
                self.calls += 1
                if self.calls == 1:
                    return True
                self.second_standby_entered.set()
                stop_event.wait(3)
                return False
            finally:
                self.mic.active_streams -= 1

    class DummyVad:
        def speech_probability(self, frame):
            return 0.0

        def reset(self):
            pass

    class ScriptedPlayback:
        def __init__(self):
            self.spoken_samples = 0
            self.done = threading.Event()

        def play(self, audio, sample_rate):
            self.spoken_samples += audio.size
            self.done.set()

        def stop(self):
            pass

    mic = ScriptedMic()
    wake_detector = ScriptedWakeDetector(mic)
    playback = ScriptedPlayback()
    states = []
    wake_hits = []
    transcripts = []

    worker = VoiceWorker(
        mic,
        MockTranscriber(),
        MockSynthesizer(),
        playback,
        wake_detector=wake_detector,
        vad=DummyVad(),
        wake_word_enabled=True,
    )
    worker.state_changed.connect(states.append)
    worker.wake_word_detected.connect(lambda: wake_hits.append(True))
    worker.transcription_ready.connect(transcripts.append)
    worker.start()
    _wait_worker_ready(qtbot, worker)

    qtbot.waitUntil(lambda: bool(wake_hits) and bool(transcripts), timeout=3000)

    transcript = transcripts[0]
    assert transcript == "recognized locally"
    # Wake monitoring stays paused after transcription until TTS/turn completes.
    assert not wake_detector.second_standby_entered.is_set()

    # Route transcript locally using the existing AIRouter with cloud disabled.
    settings = Settings()
    local_provider = TrackingLocalProvider()
    cloud_provider = TrackingCloudProvider()
    conversation = ConversationManager(
        AIRouter(settings, local_provider, cloud_provider),
        settings,
    )
    ai_response = asyncio.run(
        conversation.send(
            transcript,
            preference=RoutingPreference.LOCAL,
            allow_cloud=False,
        )
    )
    assert ai_response.success
    assert local_provider.calls and not cloud_provider.calls

    assert worker.speak(ai_response.text)
    qtbot.waitUntil(playback.done.is_set, timeout=3000)
    qtbot.waitUntil(wake_detector.second_standby_entered.is_set, timeout=3000)

    assert mic.utterance_calls == 1
    assert mic.max_concurrent_streams == 1
    assert "standby" in states
    assert "listening" in states
    assert "processing" in states
    assert "speaking" in states
    assert worker.shutdown()


def test_voice_worker_wake_word_cancellations_across_lifecycle(qtbot):
    class ControllableWakeDetector:
        def __init__(self):
            self.calls = 0
            self.started = threading.Event()
            self.stopped = threading.Event()
            self.trigger = threading.Event()

        def wait_for_wake_word(self, stop_event):
            self.calls += 1
            self.started.set()
            while not stop_event.is_set():
                if self.trigger.wait(0.02):
                    self.trigger.clear()
                    return True
            self.stopped.set()
            return False

    class DummyVad:
        def speech_probability(self, frame):
            return 0.0

        def reset(self):
            pass

    class ControllableUtteranceMic:
        def __init__(self):
            self.started = threading.Event()
            self.stopped = threading.Event()

        def record_until_stopped(self, stop_event):
            return np.ones(1600, dtype=np.float32)

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2, vad_threshold=0.5):
            self.started.set()
            stop_event.wait(3)
            self.stopped.set()
            return np.empty(0, dtype=np.float32)

    # 1. Cancel during wake monitoring (disable toggle -> idle).
    wake = ControllableWakeDetector()
    mic = ControllableUtteranceMic()
    playback = BlockingPlayback()
    worker = VoiceWorker(
        mic,
        MockTranscriber(),
        MockSynthesizer(),
        playback,
        wake_detector=wake,
        vad=DummyVad(),
        wake_word_enabled=True,
    )
    worker.start()
    _wait_worker_ready(qtbot, worker)
    qtbot.waitUntil(wake.started.is_set, timeout=3000)

    assert worker.set_wake_word_enabled(False)
    qtbot.waitUntil(wake.stopped.is_set, timeout=3000)
    qtbot.waitUntil(lambda: worker._wake_task is None, timeout=3000)

    # 2. Re-enable, trigger wake word, then cancel during command capture.
    calls_before_reenable = wake.calls
    wake.stopped.clear()
    assert worker.set_wake_word_enabled(True)
    qtbot.waitUntil(lambda: wake.calls > calls_before_reenable, timeout=3000)
    calls_before_trigger = wake.calls
    wake.trigger.set()
    qtbot.waitUntil(mic.started.is_set, timeout=3000)
    assert worker.stop_listening()
    qtbot.waitUntil(mic.stopped.is_set, timeout=3000)

    # Empty cancelled capture returns to standby automatically.
    qtbot.waitUntil(lambda: wake.calls > calls_before_trigger, timeout=3000)

    # 3. Cancel during TTS via stop_speaking returns to standby automatically.
    calls_before_speak = wake.calls
    assert worker.speak("Speak response")
    qtbot.waitUntil(playback.started.is_set, timeout=3000)
    assert worker.stop_speaking()
    qtbot.waitUntil(playback.stopped.is_set, timeout=3000)
    qtbot.waitUntil(lambda: wake.calls > calls_before_speak, timeout=3000)

    assert worker.shutdown()
    assert wake.stopped.is_set()


def test_voice_worker_prevents_overlapping_streams_and_handles_wake_errors(qtbot):
    class BlockingWakeDetector:
        def __init__(self, mic, *, error=None):
            self.mic = mic
            self.error = error
            self.started = threading.Event()
            self.calls = 0

        def wait_for_wake_word(self, stop_event):
            self.calls += 1
            self.mic.active_streams += 1
            self.mic.max_concurrent = max(
                self.mic.max_concurrent, self.mic.active_streams
            )
            try:
                self.started.set()
                if self.error is not None:
                    raise self.error
                stop_event.wait(3)
                return False
            finally:
                self.mic.active_streams -= 1

    class SharedTrackingMic:
        def __init__(self):
            self.active_streams = 0
            self.max_concurrent = 0
            self.started = threading.Event()

        def record_until_stopped(self, stop_event):
            self.active_streams += 1
            self.max_concurrent = max(self.max_concurrent, self.active_streams)
            try:
                self.started.set()
                stop_event.wait(3)
                return np.ones(1600, dtype=np.float32)
            finally:
                self.active_streams -= 1

    # Rapid enable calls must not create duplicate wake tasks; manual start_listening
    # must close wake monitoring before opening capture.
    mic = SharedTrackingMic()
    wake = BlockingWakeDetector(mic)
    worker = VoiceWorker(
        mic,
        MockTranscriber(),
        MockSynthesizer(),
        BlockingPlayback(),
        wake_detector=wake,
        wake_word_enabled=True,
    )
    worker.start()
    _wait_worker_ready(qtbot, worker)
    qtbot.waitUntil(wake.started.is_set, timeout=3000)
    assert worker.set_wake_word_enabled(True)
    assert worker.start_listening()
    assert worker.start_listening()
    qtbot.waitUntil(mic.started.is_set, timeout=3000)
    assert worker.stop_listening()
    qtbot.waitUntil(lambda: worker._record_task is None, timeout=3000)
    assert mic.max_concurrent == 1
    assert wake.calls >= 1
    assert worker.shutdown()

    # Wake-word error emits voice_error and disables wake monitoring cleanly without looping.
    err_mic = SharedTrackingMic()
    err_wake = BlockingWakeDetector(
        err_mic, error=MicrophoneUnavailableError("Microphone unavailable.")
    )
    err_worker = VoiceWorker(
        err_mic,
        MockTranscriber(),
        MockSynthesizer(),
        BlockingPlayback(),
        wake_detector=err_wake,
        wake_word_enabled=True,
    )
    err_worker.start()
    with qtbot.waitSignal(err_worker.voice_error, timeout=3000) as blocker:
        pass
    assert blocker.args == ["Microphone unavailable."]
    qtbot.waitUntil(lambda: not err_worker._wake_word_enabled, timeout=3000)
    assert err_wake.calls == 1
    assert err_worker.shutdown()


def test_voice_worker_resumes_standby_on_transcription_error_or_resume_call(qtbot):
    class OneShotWakeDetector:
        def __init__(self):
            self.calls = 0
            self.resumed = threading.Event()

        def wait_for_wake_word(self, stop_event):
            self.calls += 1
            if self.calls == 1:
                return True
            self.resumed.set()
            stop_event.wait(3)
            return False

    class SimpleMic:
        def record_until_stopped(self, stop_event):
            return np.ones(1600, dtype=np.float32)

    wake = OneShotWakeDetector()
    worker = VoiceWorker(
        SimpleMic(),
        MockTranscriber(error=TranscriptionError("Transcription failed.")),
        MockSynthesizer(),
        BlockingPlayback(),
        wake_detector=wake,
        wake_word_enabled=True,
    )
    worker.start()
    with qtbot.waitSignal(worker.voice_error, timeout=3000) as blocker:
        pass
    assert blocker.args == ["Transcription failed."]
    qtbot.waitUntil(wake.resumed.is_set, timeout=3000)
    assert worker.shutdown()

    # When transcription succeeds but AI fails/is muted, resume_wake_word returns to standby.
    wake2 = OneShotWakeDetector()
    worker2 = VoiceWorker(
        SimpleMic(),
        MockTranscriber(),
        MockSynthesizer(),
        BlockingPlayback(),
        wake_detector=wake2,
        wake_word_enabled=True,
    )
    worker2.start()
    with qtbot.waitSignal(worker2.transcription_ready, timeout=3000):
        pass
    assert not wake2.resumed.is_set()
    assert worker2.resume_wake_word()
    qtbot.waitUntil(wake2.resumed.is_set, timeout=3000)
    assert worker2.shutdown()


def test_rolling_audio_buffer_enforces_capacity_and_zeroes_on_clear():
    buf = RollingAudioBuffer(max_seconds=2.5, sample_rate=16000)
    assert buf.capacity == 40000
    assert buf.size == 0

    small_buf = RollingAudioBuffer(max_seconds=0.5, sample_rate=10)
    assert small_buf.capacity == 5
    small_buf.append(np.array([1, 2, 3], dtype=np.float32))
    assert np.allclose(small_buf.snapshot(), [1, 2, 3])
    small_buf.append(np.array([4, 5, 6, 7], dtype=np.float32))
    assert small_buf.size == 5
    assert small_buf.duration_seconds == 0.5
    assert np.allclose(small_buf.snapshot(), [3, 4, 5, 6, 7])

    small_buf.append(np.array([10, 11, 12, 13, 14, 15], dtype=np.float32))
    assert np.allclose(small_buf.snapshot(), [11, 12, 13, 14, 15])

    small_buf.clear()
    assert small_buf.size == 0
    assert small_buf.snapshot().size == 0
    assert np.allclose(small_buf._buffer, 0.0)


def test_silero_vad_detector_streams_frames_propagates_state_and_resets(monkeypatch):
    seen_calls = []

    class FakeSession:
        def run(self, output_names, feeds):
            del output_names
            seen_calls.append(
                (
                    feeds["input"].copy(),
                    feeds["h"].copy(),
                    feeds["c"].copy(),
                )
            )
            prob = float(np.mean(np.abs(feeds["input"][:, VAD_CONTEXT_SAMPLES:])))
            return (
                np.array([prob], dtype=np.float32),
                np.ones((1, 1, 128), dtype=np.float32),
                np.full((1, 1, 128), 2.0, dtype=np.float32),
            )

    load_calls = 0

    def fake_get_vad_model():
        nonlocal load_calls
        load_calls += 1
        return type("FakeModel", (), {"session": FakeSession()})()

    monkeypatch.setattr(vad, "get_vad_model", fake_get_vad_model)
    detector = SileroVadDetector()

    # Empty frame returns 0 without loading model.
    assert detector.speech_probability(np.empty(0, dtype=np.float32)) == 0.0
    assert load_calls == 0

    first = np.full(VAD_FRAME_SAMPLES, 0.4, dtype=np.float32)
    second = np.full(VAD_FRAME_SAMPLES, 0.8, dtype=np.float32)
    assert detector.speech_probability(first) == pytest.approx(0.4)
    assert detector.speech_probability(second) == pytest.approx(0.8)
    assert load_calls == 1

    # Second call received context from first frame and updated hidden states.
    assert seen_calls[1][0].shape == (1, VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES)
    assert np.allclose(seen_calls[1][0][0, :VAD_CONTEXT_SAMPLES], 0.4)
    assert np.allclose(seen_calls[1][1], 1.0)
    assert np.allclose(seen_calls[1][2], 2.0)

    # Multi-frame and short frames are handled cleanly, clamped to [0, 1].
    multi = np.full(VAD_FRAME_SAMPLES + 100, 1.5, dtype=np.float32)
    assert detector.speech_probability(multi) == 1.0

    detector.reset()
    detector.speech_probability(np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32))
    assert np.allclose(seen_calls[-1][0], 0.0)
    assert np.allclose(seen_calls[-1][1], 0.0)
    assert np.allclose(seen_calls[-1][2], 0.0)


def test_silero_vad_detector_wraps_load_and_inference_errors(monkeypatch, caplog):
    monkeypatch.setattr(
        vad,
        "get_vad_model",
        lambda: (_ for _ in ()).throw(RuntimeError("missing onnx")),
    )
    with caplog.at_level("ERROR", logger="caraxes.speech.vad"):
        with pytest.raises(SpeechModelUnavailableError, match="voice activity detection"):
            SileroVadDetector().speech_probability(
                np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
            )
    assert "RuntimeError" in caplog.text


def test_bundled_silero_vad_scores_silence_low():
    detector = SileroVadDetector()
    prob = detector.speech_probability(np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32))
    assert 0.0 <= prob < 0.5
    detector.reset()


class _StreamingMockInputStream:
    def __init__(self, *, chunks, callback, stop_event=None, stop_after_chunks=False, **kwargs):
        self.chunks = chunks
        self.callback = callback
        self.stop_event = stop_event
        self.stop_after_chunks = stop_after_chunks
        self.kwargs = kwargs
        self.closed = False
        self._thread = None

    def __enter__(self):
        def feed():
            for chunk in self.chunks:
                if self.stop_event is not None and self.stop_event.is_set():
                    break
                self.callback(chunk.reshape(-1, 1), len(chunk), None, None)
            if self.stop_after_chunks and self.stop_event is not None:
                self.stop_event.set()

        self._thread = threading.Thread(target=feed, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        if self._thread is not None:
            self._thread.join(timeout=1)
        self.closed = True
        return False


def test_microphone_stream_audio_streams_16khz_mono_and_closes_stream(monkeypatch):
    stop_event = threading.Event()
    chunks = [np.full(512, 0.25, dtype=np.float32) for _ in range(3)]
    created_streams = []

    def make_stream(**kwargs):
        stream = _StreamingMockInputStream(
            chunks=chunks,
            stop_event=stop_event,
            **kwargs,
        )
        created_streams.append(stream)
        return stream

    monkeypatch.setattr(sd, "InputStream", make_stream)
    received = []

    def on_chunk(chunk):
        received.append(chunk)
        if len(received) == 3:
            stop_event.set()

    SoundDeviceMicrophone().stream_audio(stop_event, on_chunk)

    assert len(received) == 3
    assert all(c.dtype == np.float32 and c.shape == (512,) for c in received)
    assert created_streams[0].kwargs["samplerate"] == 16000
    assert created_streams[0].kwargs["channels"] == 1
    assert created_streams[0].kwargs["blocksize"] == 512
    assert created_streams[0].closed


def test_microphone_record_utterance_stops_after_trailing_silence(monkeypatch):
    # 5 silent pre-roll frames, 4 speech frames (value 0.9), 45 trailing silent frames (>1.2s at 32ms/frame)
    silence = np.zeros(512, dtype=np.float32)
    speech = np.full(512, 0.9, dtype=np.float32)
    chunks = [silence] * 5 + [speech] * 4 + [silence] * 45
    created_streams = []

    class FakeVad:
        def __init__(self):
            self.reset_calls = 0

        def speech_probability(self, frame):
            return 0.9 if float(np.mean(np.abs(frame))) > 0.5 else 0.05

        def reset(self):
            self.reset_calls += 1

    def make_stream(**kwargs):
        stream = _StreamingMockInputStream(chunks=chunks, **kwargs)
        created_streams.append(stream)
        return stream

    monkeypatch.setattr(sd, "InputStream", make_stream)
    fake_vad = FakeVad()
    stop_event = threading.Event()

    audio = SoundDeviceMicrophone().record_utterance(
        stop_event,
        vad=fake_vad,
        silence_seconds=1.2,
        vad_threshold=0.5,
        pre_roll_seconds=0.1,
    )

    # Pre-roll (~3 frames at 0.1s=1600 samples) + 4 speech frames + 38 silent frames (1.2s = 19200 samples -> 38*512=19456)
    assert audio.dtype == np.float32
    assert audio.size == 1600 + (4 + 38) * 512
    assert fake_vad.reset_calls == 2
    assert created_streams[0].closed


def test_microphone_record_utterance_returns_empty_on_initial_silence_and_errors_on_failure(monkeypatch):
    silence = np.zeros(512, dtype=np.float32)
    chunks = [silence] * 10

    class SilentVad:
        def speech_probability(self, frame):
            return 0.0

        def reset(self):
            pass

    monkeypatch.setattr(
        sd,
        "InputStream",
        lambda **kwargs: _StreamingMockInputStream(chunks=chunks, **kwargs),
    )
    empty_audio = SoundDeviceMicrophone().record_utterance(
        threading.Event(),
        vad=SilentVad(),
        initial_speech_timeout_seconds=0.25,
    )
    assert empty_audio.size == 0

    def broken_stream(**kwargs):
        raise sd.PortAudioError("device unavailable")

    monkeypatch.setattr(sd, "InputStream", broken_stream)
    with pytest.raises(MicrophoneUnavailableError, match="Windows microphone privacy"):
        SoundDeviceMicrophone().record_utterance(threading.Event(), vad=SilentVad())

    monkeypatch.setattr(
        sd,
        "InputStream",
        lambda **kwargs: _StreamingMockInputStream(
            chunks=[],
            stop_event=threading.Event(),
            stop_after_chunks=False,
            **kwargs,
        ),
    )
    # Without stop_event and with no chunks (hit deadline), raises MicrophoneUnavailableError.
    with pytest.raises(MicrophoneUnavailableError, match="No microphone audio"):
        SoundDeviceMicrophone(max_duration_seconds=0.05).record_utterance(
            threading.Event(),
            vad=SilentVad(),
        )


def test_faster_whisper_transcribe_phrase_uses_initial_prompt_and_allows_empty(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "whisper-base"
    model_path.mkdir()
    calls = []

    class MockWhisperModel:
        def __init__(self, path, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            calls.append((audio.size, kwargs))
            return iter([]), object()

    monkeypatch.setattr(transcriber, "WhisperModel", MockWhisperModel)
    service = FasterWhisperTranscriber(Settings(whisper_model_path=model_path))
    result = service.transcribe_phrase(
        np.ones(1600, dtype=np.float32),
        initial_prompt="CARAXES",
    )

    assert result == ""
    assert calls[0][1] == {
        "beam_size": 1,
        "vad_filter": False,
        "without_timestamps": True,
        "initial_prompt": "CARAXES",
    }


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("Hey CARAXES", True),
        ("Hey, Caraxes!", True),
        ("Hey Caraxis, open notes", True),
        ("hey karaxes", True),
        ("Hey Coraxes", True),
        ("Hey car axes", True),
        ("Hey car axis", True),
        ("Caraxes", False),
        ("Tell me about Caraxes", False),
        ("Hey Alexa", False),
        ("Hey car access", False),
        ("Hey Caracas", False),
        ("What time is it?", False),
        ("", False),
    ],
)
def test_matches_wake_phrase_and_rejects_false_positives(transcript, expected):
    assert matches_wake_phrase(transcript, "Hey CARAXES") is expected


def test_matches_custom_wake_phrase():
    assert matches_wake_phrase("Okay assistant start now", "Okay Assistant")
    assert not matches_wake_phrase("Okay computer", "Okay Assistant")


def test_wake_word_detector_gates_whisper_on_vad_and_detects_phrase():
    silence = np.zeros(512, dtype=np.float32)
    speech = np.full(512, 0.8, dtype=np.float32)
    chunks = [silence] * 10 + [speech] * 5 + [silence] * 8 + [speech] * 5 + [silence] * 10

    class FakeStreamingMic:
        def __init__(self):
            self.stream_calls = 0

        def record_until_stopped(self, stop_event):
            raise AssertionError("not used")

        def stream_audio(self, stop_event, on_chunk, *, block_size=512):
            self.stream_calls += 1
            assert block_size == 512
            for chunk in chunks:
                if stop_event.is_set():
                    break
                if on_chunk(chunk) is False:
                    break

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2):
            raise AssertionError("not used")

    class FakeVad:
        def __init__(self):
            self.reset_calls = 0

        def speech_probability(self, frame):
            return 0.9 if float(np.mean(np.abs(frame))) > 0.5 else 0.05

        def reset(self):
            self.reset_calls += 1

    class FakeTranscriber:
        def __init__(self):
            self.calls = []
            self._responses = iter(["unrelated chatter", "Hey Caraxis!"])

        def transcribe(self, audio):
            raise AssertionError("transcribe_phrase should be preferred")

        def transcribe_phrase(self, audio, *, initial_prompt=None):
            self.calls.append((audio.size, initial_prompt))
            assert audio.size <= int(2.5 * 16000)
            return next(self._responses)

    mic = FakeStreamingMic()
    fake_vad = FakeVad()
    fake_transcriber = FakeTranscriber()
    detector = VadWhisperWakeWordDetector(
        mic,
        fake_vad,
        fake_transcriber,
        phrase="Hey CARAXES",
        buffer_seconds=2.5,
        vad_threshold=0.5,
    )

    assert detector.wait_for_wake_word(threading.Event()) is True
    assert mic.stream_calls == 1
    assert len(fake_transcriber.calls) == 2
    assert fake_transcriber.calls[0][1] == "CARAXES"
    assert fake_vad.reset_calls == 2


def test_wake_word_detector_skips_whisper_on_silence_and_short_clicks():
    silence = np.zeros(512, dtype=np.float32)
    click = np.full(512, 0.9, dtype=np.float32)
    # 1-frame click followed by silence, then pure silence -> Whisper must never run.
    chunks = [silence] * 5 + [click] + [silence] * 12

    class FakeStreamingMic:
        def record_until_stopped(self, stop_event):
            raise AssertionError("not used")

        def stream_audio(self, stop_event, on_chunk, *, block_size=512):
            for chunk in chunks:
                if on_chunk(chunk) is False:
                    break

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2):
            raise AssertionError("not used")

    class FakeVad:
        def speech_probability(self, frame):
            return 0.9 if float(np.mean(np.abs(frame))) > 0.5 else 0.05

        def reset(self):
            pass

    class NeverCalledTranscriber:
        def transcribe(self, audio):
            raise AssertionError("Whisper must not run on silence or 1-frame clicks")

    detector = VadWhisperWakeWordDetector(
        FakeStreamingMic(),
        FakeVad(),
        NeverCalledTranscriber(),
    )
    assert detector.wait_for_wake_word(threading.Event()) is False


def test_wake_word_detector_respects_stop_event_and_clears_buffer(monkeypatch):
    speech = np.full(512, 0.8, dtype=np.float32)
    stop_event = threading.Event()
    created_buffers = []
    real_buffer = RollingAudioBuffer

    def tracking_buffer(**kwargs):
        buf = real_buffer(**kwargs)
        created_buffers.append(buf)
        return buf

    monkeypatch.setattr("caraxes.speech.wake_word.RollingAudioBuffer", tracking_buffer)

    class CancellingMic:
        def record_until_stopped(self, stop_event):
            raise AssertionError("not used")

        def stream_audio(self, stop, on_chunk, *, block_size=512):
            on_chunk(speech)
            on_chunk(speech)
            stop.set()
            on_chunk(speech)

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2):
            raise AssertionError("not used")

    class FakeVad:
        def speech_probability(self, frame):
            return 0.9

        def reset(self):
            pass

    class DummyTranscriber:
        def transcribe(self, audio):
            return ""

    detector = VadWhisperWakeWordDetector(
        CancellingMic(),
        FakeVad(),
        DummyTranscriber(),
    )
    assert detector.wait_for_wake_word(stop_event) is False
    assert created_buffers[0].size == 0
    assert np.allclose(created_buffers[0]._buffer, 0.0)


def test_wake_word_detector_propagates_mic_and_wraps_unexpected_errors():
    class BrokenMic:
        def record_until_stopped(self, stop_event):
            raise AssertionError("not used")

        def stream_audio(self, stop_event, on_chunk, *, block_size=512):
            raise MicrophoneUnavailableError("mic blocked")

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2):
            raise AssertionError("not used")

    class BrokenRuntimeMic:
        def record_until_stopped(self, stop_event):
            raise AssertionError("not used")

        def stream_audio(self, stop_event, on_chunk, *, block_size=512):
            raise RuntimeError("unexpected stream error")

        def record_utterance(self, stop_event, *, vad, silence_seconds=1.2):
            raise AssertionError("not used")

    class DummyVad:
        def speech_probability(self, frame):
            return 0.0

        def reset(self):
            pass

    class DummyTranscriber:
        def transcribe(self, audio):
            return ""

    with pytest.raises(MicrophoneUnavailableError):
        VadWhisperWakeWordDetector(
            BrokenMic(), DummyVad(), DummyTranscriber()
        ).wait_for_wake_word(threading.Event())

    from caraxes.speech.errors import WakeWordError

    with pytest.raises(WakeWordError, match="Local wake-word detection failed"):
        VadWhisperWakeWordDetector(
            BrokenRuntimeMic(), DummyVad(), DummyTranscriber()
        ).wait_for_wake_word(threading.Event())
