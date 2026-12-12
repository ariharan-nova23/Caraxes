"""Offline Windows SAPI speech synthesis using System.Speech via PowerShell."""

from __future__ import annotations

import base64
import io
import logging
import os
import subprocess
import wave
from threading import Event, Lock

import numpy as np

from caraxes.speech.errors import SpeechSynthesisError
from caraxes.speech.wav import decode_wav_audio

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_SAPI_SYNTHESIS_SCRIPT = "\n".join(
    [
        "$ErrorActionPreference = 'Stop'",
        "Add-Type -AssemblyName System.Speech",
        "[Console]::InputEncoding = [System.Text.Encoding]::UTF8",
        "$text = [Console]::In.ReadToEnd()",
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "try {",
        "    $stream = New-Object System.IO.MemoryStream",
        "    try {",
        "        $synth.SetOutputToWaveStream($stream)",
        "        $synth.Speak($text)",
        "        $bytes = $stream.ToArray()",
        "        $stdout = [Console]::OpenStandardOutput()",
        "        $stdout.Write($bytes, 0, $bytes.Length)",
        "        $stdout.Flush()",
        "    }",
        "    finally {",
        "        $stream.Dispose()",
        "    }",
        "}",
        "finally {",
        "    $synth.Dispose()",
        "}",
    ]
)
_ENCODED_SAPI_SCRIPT = base64.b64encode(
    _SAPI_SYNTHESIS_SCRIPT.encode("utf-16le")
).decode("ascii")


class WindowsSapiSynthesizer:
    """Synthesize offline speech in memory with Windows System.Speech."""

    def __init__(self, *, timeout_seconds: float = 30.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds
        self._process_lock = Lock()
        self._active_process: subprocess.Popen[bytes] | None = None
        self._cancel_event: Event | None = None

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if os.name != "nt":
            raise SpeechSynthesisError(
                "Windows SAPI speech synthesis is only supported on Windows."
            )
        if not text.strip():
            return np.empty(0, dtype=np.float32), 22050

        cancel_event = Event()
        process: subprocess.Popen[bytes] | None = None
        try:
            process = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    _ENCODED_SAPI_SCRIPT,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_CREATE_NO_WINDOW,
            )
            with self._process_lock:
                self._active_process = process
                self._cancel_event = cancel_event

            stdout_bytes, stderr_bytes = process.communicate(
                input=text.encode("utf-8"),
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            if process is not None:
                self._terminate_process(process)
            if cancel_event.is_set():
                return np.empty(0, dtype=np.float32), 22050
            logger.warning(
                "Windows SAPI speech synthesis timed out after %.1fs.",
                self.timeout_seconds,
            )
            raise SpeechSynthesisError(
                "Offline Windows speech synthesis timed out."
            ) from exc
        except OSError as exc:
            logger.exception(
                "Windows SAPI speech synthesis process failed (%s).",
                type(exc).__name__,
            )
            raise SpeechSynthesisError(
                "Offline Windows speech synthesis could not start."
            ) from exc
        finally:
            if process is not None:
                self._cleanup_process(process)
            with self._process_lock:
                if self._active_process is process:
                    self._active_process = None
                if self._cancel_event is cancel_event:
                    self._cancel_event = None

        if cancel_event.is_set():
            return np.empty(0, dtype=np.float32), 22050

        if process.returncode != 0:
            stderr_summary = _first_line(stderr_bytes)
            if stderr_summary:
                logger.warning(
                    "Windows SAPI speech synthesis failed (exit %s): %s",
                    process.returncode,
                    stderr_summary,
                )
            else:
                logger.warning(
                    "Windows SAPI speech synthesis failed (exit %s).",
                    process.returncode,
                )
            raise SpeechSynthesisError(
                "Offline Windows speech synthesis failed. Check Windows speech voices and audio output."
            )

        if not stdout_bytes:
            logger.warning("Windows SAPI speech synthesis produced empty output.")
            raise SpeechSynthesisError(
                "Offline Windows speech synthesis produced no audio."
            )

        audio_file = io.BytesIO(stdout_bytes)
        try:
            return decode_wav_audio(audio_file)
        except SpeechSynthesisError:
            raise
        except (OSError, wave.Error, ValueError) as exc:
            logger.exception(
                "Windows SAPI WAV decoding failed (%s).",
                type(exc).__name__,
            )
            raise SpeechSynthesisError(
                "Offline Windows speech synthesis returned invalid audio."
            ) from exc
        finally:
            audio_file.close()

    def cancel(self) -> None:
        """Terminate any active SAPI synthesis subprocess."""
        with self._process_lock:
            process = self._active_process
            cancel_event = self._cancel_event
        if cancel_event is not None:
            cancel_event.set()
        if process is not None:
            self._terminate_process(process)

    @staticmethod
    def _terminate_process(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is not None:
            return
        try:
            process.kill()
        except OSError:
            pass

    @staticmethod
    def _cleanup_process(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _first_line(stderr_bytes: bytes) -> str:
    if not stderr_bytes:
        return ""
    text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    return text.splitlines()[0][:200]
