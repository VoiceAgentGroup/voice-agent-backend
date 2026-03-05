from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, Optional

import requests

from ..interfaces import TTS


class MossTTSRealtime(TTS):
    """
    HTTP-based MOSS realtime TTS adapter.
    Uses the same call pattern as `moss_tts_realtime/tts_client.py`:
    POST JSON to `/tts/stream` and consume streaming PCM bytes.
    """

    DEFAULT_URL = "http://127.0.0.1:8083/tts/stream"
    DEFAULT_CHUNK_SIZE = 4096
    DEFAULT_CONNECT_TIMEOUT = 10.0
    DEFAULT_READ_TIMEOUT = 600.0

    def clone(self) -> "MossTTSRealtime":
        return MossTTSRealtime(
            url=self.url,
            user_text=self.user_text,
            prompt_audio=self.prompt_audio,
            user_audio=self.user_audio,
            chunk_size=self._chunk_size,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
            extra_payload=self._extra_payload.copy(),
            extra_headers=self._extra_headers.copy(),
        )

    def __init__(
        self,
        url: str = DEFAULT_URL,
        user_text: str = "",
        prompt_audio: Optional[str] = None,
        user_audio: Optional[str] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        extra_payload: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.url = url
        self.user_text = user_text
        self.prompt_audio = prompt_audio
        self.user_audio = user_audio
        self._chunk_size = max(1, int(chunk_size))
        self._connect_timeout = float(connect_timeout)
        self._read_timeout = float(read_timeout)
        self._extra_payload: Dict[str, Any] = (
            extra_payload.copy() if extra_payload else {}
        )
        self._extra_headers: Dict[str, str] = (
            extra_headers.copy() if extra_headers else {}
        )

    def _build_payload(self, text: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"text": text}
        if self.user_text:
            payload["user_text"] = self.user_text
        if self.prompt_audio:
            payload["prompt_audio"] = self.prompt_audio
        if self.user_audio:
            payload["user_audio"] = self.user_audio
        payload.update(self._extra_payload)
        return payload

    def synthesize_stream(
        self, text: str, chunk_timeout: Optional[float] = None
    ) -> Iterable[bytes]:
        if not text or not text.strip():
            raise ValueError("Text for MossTTSRealtime synthesis cannot be empty.")

        payload = self._build_payload(text)
        read_timeout = (
            self._read_timeout if chunk_timeout is None else float(chunk_timeout)
        )
        timeout = (self._connect_timeout, read_timeout)
        got_audio = False

        try:
            with requests.post(
                self.url,
                json=payload,
                headers=self._extra_headers or None,
                stream=True,
                timeout=timeout,
            ) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=self._chunk_size):
                    if not chunk:
                        continue
                    got_audio = True
                    yield chunk
        except requests.RequestException as exc:
            raise RuntimeError(f"MossTTSRealtime streaming failed: {exc}") from exc

        if not got_audio:
            raise RuntimeError("MossTTSRealtime returned no audio data.")

    def synthesize(self, text: str) -> bytes:
        return b"".join(self.synthesize_stream(text))

    async def async_synthesize(self, text: str) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.synthesize, text)

    def set_voice(self, voice_names: list[str]) -> None:
        if not voice_names:
            return
        self.prompt_audio = voice_names[0]
