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
from caraxes.speech.microphone import SoundDeviceMicrophone
from caraxes.speech import piper, sapi, transcriber
from caraxes.speech.piper import PiperSynthesizer, SoundDevicePlayback
from caraxes.speech.sapi import WindowsSapiSynthesizer
from caraxes.speech.transcriber import FasterWhisperTranscriber
from caraxes.speech.tts import FallbackSynthesizer, create_synthesizer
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
