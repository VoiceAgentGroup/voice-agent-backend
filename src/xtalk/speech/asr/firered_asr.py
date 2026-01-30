"""
FireRed ASR implementation for xtalk.

This module provides a wrapper for the FireRed ASR service, which is compatible
with OpenAI's audio transcription API format.
"""

from __future__ import annotations

import io
import wave
from typing import Optional

import aiohttp
import requests

from ..interfaces import ASR
from ...log_utils import logger


class FireRedASR(ASR):
    """
    FireRed ASR wrapper using OpenAI-compatible audio transcription API.

    The service expects audio uploaded as a WAV file via multipart/form-data,
    and returns transcription results in JSON format with a `sentences` field.

    Usage example:
        asr = FireRedASR(
            base_url="http://asr-service:8000",
            model="s",
            api_key="n",
        )
        text = asr.recognize(audio_bytes)
    """

    TARGET_SAMPLE_RATE = 16000

    def __init__(
        self,
        *,
        base_url: str = "http://asr-service:8000",
        model: str = "s",
        api_key: Optional[str] = None,
        language: str = "zh",
        request_timeout: float = 30.0,
        stream_chunk_secs: float = 0.6,
    ) -> None:
        """
        Initialize FireRed ASR client.

        Args:
            base_url: Base URL for the FireRed ASR service.
            model: Model identifier (e.g., "s" for standard model).
            api_key: Optional API key for authentication.
            language: Language code for transcription (default: "zh").
            request_timeout: HTTP request timeout in seconds.
            stream_chunk_secs: Hint for streaming chunk duration (seconds).
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "n"
        self.language = language
        self.request_timeout = float(request_timeout)
        self.stream_chunk_secs = float(stream_chunk_secs)

    def recognize(self, audio: bytes) -> str:
        """
        Perform one-shot speech recognition.

        Args:
            audio: PCM 16-bit mono 16kHz audio bytes.

        Returns:
            Transcribed text string.
        """
        if not audio:
            return ""

        wav_data = self._pcm_to_wav(audio)
        url = f"{self.base_url}/audio/transcriptions"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        files = {
            "file": ("audio.wav", wav_data, "audio/wav"),
        }
        data = {
            "model": self.model,
        }

        try:
            resp = requests.post(
                url,
                headers=headers,
                files=files,
                data=data,
                timeout=self.request_timeout,
            )
        except requests.RequestException as exc:
            logger.error("FireRedASR HTTP request failed: %s", exc)
            raise RuntimeError(f"FireRedASR request failed: {exc}") from exc

        if resp.status_code != 200:
            text_preview = resp.text[:200]
            logger.error(
                "FireRedASR transcription failed: HTTP %s %s",
                resp.status_code,
                text_preview,
            )
            raise RuntimeError(
                f"FireRedASR transcription failed: HTTP {resp.status_code} {text_preview}"
            )

        try:
            result = resp.json()
        except ValueError as exc:
            logger.error("FireRedASR invalid JSON response: %s", resp.text[:200])
            raise RuntimeError(
                f"FireRedASR invalid JSON response: {resp.text[:200]}"
            ) from exc

        return self._extract_text(result)

    async def async_recognize(self, audio: bytes) -> str:
        """
        Async one-shot speech recognition.

        Args:
            audio: PCM 16-bit mono 16kHz audio bytes.

        Returns:
            Transcribed text string.
        """
        if not audio:
            return ""

        wav_data = self._pcm_to_wav(audio)
        url = f"{self.base_url}/audio/transcriptions"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        form = aiohttp.FormData()
        form.add_field("model", self.model)
        form.add_field(
            "file",
            wav_data,
            content_type="audio/wav",
            filename="audio.wav",
        )

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.post(url, headers=headers, data=form) as resp:
                    body = await resp.text()
                    if resp.status != 200:
                        logger.error(
                            "FireRedASR transcription failed: HTTP %s %s",
                            resp.status,
                            body[:200],
                        )
                        raise RuntimeError(
                            f"FireRedASR transcription failed: HTTP {resp.status} {body[:200]}"
                        )
                    try:
                        result = await resp.json()
                    except ValueError as exc:
                        logger.error("FireRedASR invalid JSON response: %s", body[:200])
                        raise RuntimeError(
                            f"FireRedASR invalid JSON response: {body[:200]}"
                        ) from exc
                    return self._extract_text(result)
            except aiohttp.ClientError as exc:
                logger.error("FireRedASR async request failed: %s", exc)
                raise RuntimeError(f"FireRedASR async request failed: {exc}") from exc

    def reset(self) -> None:
        """Reset internal state including the mock stream recognizer."""
        # Reset the MockStreamRecognizer used by the base class for streaming
        mock_recognizer = getattr(self, "_mock_recognizer", None)
        if mock_recognizer is not None:
            mock_recognizer.reset()

    def stream_chunk_bytes_hint(self) -> int | None:
        """Return suggested chunk size in bytes for streaming."""
        secs = max(0.0, self.stream_chunk_secs)
        if secs <= 0.0:
            return None
        return int(self.TARGET_SAMPLE_RATE * 2 * secs)

    def clone(self) -> "FireRedASR":
        """Create a new FireRedASR instance with the same configuration."""
        return FireRedASR(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            language=self.language,
            request_timeout=self.request_timeout,
            stream_chunk_secs=self.stream_chunk_secs,
        )

    def _pcm_to_wav(self, pcm_data: bytes) -> bytes:
        """
        Convert raw PCM bytes to WAV format.

        Args:
            pcm_data: PCM 16-bit mono 16kHz audio bytes.

        Returns:
            WAV-formatted audio bytes.
        """
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self.TARGET_SAMPLE_RATE)
            wf.writeframes(pcm_data)
        return buf.getvalue()

    def _extract_text(self, data: dict) -> str:
        """
        Extract transcript text from the service response.

        The FireRed ASR service returns responses in the format:
        {"sentences": [{"text": "..."}]} or {"text": "..."}.

        Args:
            data: JSON response from the ASR service.

        Returns:
            Extracted transcript text.
        """
        if not data:
            return ""

        # Handle format: {"sentences": [{"text": "..."}, ...]}
        sentences = data.get("sentences")
        if isinstance(sentences, list):
            parts = [
                s.get("text", "") for s in sentences if isinstance(s, dict)
            ]
            text = "".join(parts).strip()
            if text:
                return text

        # Handle format: {"text": "..."}
        if isinstance(data.get("text"), str):
            return data["text"].strip()

        # Fallback: try to return any string value
        for key in ("transcript", "result", "output"):
            if isinstance(data.get(key), str):
                return data[key].strip()

        logger.warning("FireRedASR unexpected response format: %s", data)
        return ""
