"""
Qwen3 ASR implementation for xtalk.

This module provides a wrapper for the Qwen3 ASR service served via vLLM,
which is compatible with OpenAI's audio transcription API format.
"""

from __future__ import annotations

import io
import re
import wave
from typing import Optional

import httpx
from openai import OpenAI

from ..interfaces import ASR
from ...log_utils import logger


class Qwen3ASR(ASR):
    """
    Qwen3 ASR wrapper using OpenAI-compatible audio transcription API.

    The service is served via vLLM and expects audio uploaded via the
    OpenAI audio.transcriptions.create() API.

    Usage example:
        asr = Qwen3ASR(
            base_url="http://localhost:8077/v1",
            model="Qwen/Qwen3-ASR-1.7B",
            api_key="EMPTY",
        )
        text = asr.recognize(audio_bytes)
    """

    TARGET_SAMPLE_RATE = 16000

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8077/v1",
        model: str = "Qwen/Qwen3-ASR-1.7B",
        api_key: str = "EMPTY",
        request_timeout: float = 60.0,
        stream_chunk_secs: float = 2.0,
    ) -> None:
        """
        Initialize Qwen3 ASR client.

        Args:
            base_url: Base URL for the vLLM-served Qwen3 ASR service.
            model: Model identifier (e.g., "Qwen/Qwen3-ASR-1.7B").
            api_key: API key for authentication (default: "EMPTY").
            request_timeout: HTTP request timeout in seconds.
            stream_chunk_secs: Hint for streaming chunk duration (seconds).
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.request_timeout = float(request_timeout)
        self.stream_chunk_secs = float(stream_chunk_secs)
        
        # Initialize OpenAI client
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.request_timeout,
        )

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

        # Convert PCM to WAV format for the API
        wav_data = self._pcm_to_wav(audio)
        
        try:
            # Use OpenAI client to call the transcription API
            transcription = self._client.audio.transcriptions.create(
                model=self.model,
                file=("audio.wav", wav_data, "audio/wav"),
            )
            
            # Extract text from transcription result
            text = transcription.text if hasattr(transcription, "text") else str(transcription)
            text = self._clean_transcription_text(text)
            return text.strip() if text else ""
            
        except Exception as exc:
            logger.error("Qwen3ASR transcription failed: %s", exc)
            raise RuntimeError(f"Qwen3ASR transcription failed: {exc}") from exc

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

        # Convert PCM to WAV format
        wav_data = self._pcm_to_wav(audio)
        
        # Use httpx for async requests
        url = f"{self.base_url}/audio/transcriptions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
        }
        
        files = {
            "file": ("audio.wav", wav_data, "audio/wav"),
        }
        data = {
            "model": self.model,
        }
        
        timeout = httpx.Timeout(self.request_timeout)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                resp = await client.post(url, headers=headers, files=files, data=data)
                resp.raise_for_status()
                
                result = resp.json()
                text = result.get("text", "") if isinstance(result, dict) else str(result)
                text = self._clean_transcription_text(text)
                return text.strip() if text else ""
                
            except httpx.HTTPError as exc:
                logger.error("Qwen3ASR async transcription failed: %s", exc)
                raise RuntimeError(f"Qwen3ASR async transcription failed: {exc}") from exc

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

    def clone(self) -> "Qwen3ASR":
        """Create a new Qwen3ASR instance with the same configuration."""
        return Qwen3ASR(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            request_timeout=self.request_timeout,
            stream_chunk_secs=self.stream_chunk_secs,
        )

    def _clean_transcription_text(self, text: str) -> str:
        """
        Remove language tag prefix from transcription text.
        
        Qwen3 ASR returns text with a prefix like "language Japanese<asr_text>actual_text".
        This method removes the "language <language_name><asr_text>" prefix.
        
        Args:
            text: Raw transcription text.
            
        Returns:
            Cleaned text without language tag prefix.
        """
        if not text:
            return text
        
        # Remove "language <language_name><asr_text>" pattern at the beginning
        # Matches: "language Japanese<asr_text>", "language Chinese<asr_text>", etc.
        pattern = r"^language\s+[^<]+<asr_text>"
        cleaned = re.sub(pattern, "", text, flags=re.IGNORECASE)
        return cleaned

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
