from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import requests

from ..interfaces import TTS

try:
    import soxr  # type: ignore
except ImportError:
    soxr = None  # type: ignore

# Backend returns PCM s16le at this rate (see fast_api.py TARGET_SR / X-Audio-Sample-Rate)
MOSS_SERVER_SAMPLE_RATE = 24000


class MossTTSRealtime(TTS):
    """
    HTTP-based MOSS realtime TTS adapter.
    Uses the same call pattern as `moss_tts_realtime/tts_client.py`:
    POST JSON to `/tts/stream` and consume streaming PCM bytes.

    Backend returns 24 kHz PCM. If `sample_rate` is set to a different value
    (e.g. 48000 or 44100 for playback), output is resampled with soxr when
    available; otherwise output remains 24 kHz.

    Supports voice switching via `voices` (list of {"name", "path"}) for both
    frontend UI and LLM set_voice tool.
    """

    DEFAULT_URL = "http://127.0.0.1:8083/tts/stream"
    DEFAULT_CHUNK_SIZE = 4096
    DEFAULT_CONNECT_TIMEOUT = 10.0
    DEFAULT_READ_TIMEOUT = 600.0
    DEFAULT_SAMPLE_RATE = 24000

    def clone(self) -> "MossTTSRealtime":
        return MossTTSRealtime(
            url=self.url,
            user_text=self.user_text,
            prompt_audio=self.prompt_audio,
            user_audio=self.user_audio,
            voices=self._voices,
            sample_rate=self._sample_rate,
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
        voices: Optional[List[Dict[str, str]]] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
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
        self._voices: List[Dict[str, str]] = list(voices or [])
        self._voice_path_map: Dict[str, str] = {}
        for v in self._voices:
            name = v.get("name")
            path = v.get("path")
            if name and path:
                self._voice_path_map[name] = path
        self._sample_rate = int(sample_rate)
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
        # if self.user_text:
        #     payload["user_text"] = self.user_text
        if self.prompt_audio:
            payload["prompt_audio"] = self.prompt_audio
        # if self.user_audio:
        #     payload["user_audio"] = self.user_audio
        payload.update(self._extra_payload)
        return payload

    @staticmethod
    def _pcm_s16le_to_float32(pcm_bytes: bytes) -> np.ndarray:
        """PCM 16-bit little-endian mono -> float32 in [-1, 1]."""
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        return samples.astype(np.float32) / 32768.0

    @staticmethod
    def _float32_to_pcm_s16le(audio_float: np.ndarray) -> bytes:
        """Float32 [-1, 1] -> PCM 16-bit little-endian bytes."""
        clipped = np.clip(audio_float, -1.0, 1.0)
        return (clipped * 32767.0).astype(np.int16).tobytes()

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
        need_resample = (
            soxr is not None
            and self._sample_rate != MOSS_SERVER_SAMPLE_RATE
        )
        resampler = None
        if need_resample:
            resampler = soxr.ResampleStream(
                in_rate=MOSS_SERVER_SAMPLE_RATE,
                out_rate=self._sample_rate,
                num_channels=1,
                dtype="float32",
            )
        buffer = b""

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
                    buffer += chunk
                    # Process only complete samples (2 bytes per sample)
                    n_samples = len(buffer) // 2
                    if n_samples == 0:
                        continue
                    keep = n_samples * 2
                    use, buffer = buffer[:keep], buffer[keep:]
                    audio_float = self._pcm_s16le_to_float32(use)
                    if resampler is not None:
                        out_float = resampler.resample_chunk(audio_float, last=False)
                    else:
                        out_float = audio_float
                    if out_float.size > 0:
                        yield self._float32_to_pcm_s16le(out_float)
                # Flush resampler
                if resampler is not None:
                    tail = resampler.resample_chunk(
                        np.empty(0, dtype=np.float32), last=True
                    )
                    if tail.size > 0:
                        yield self._float32_to_pcm_s16le(tail)
                # Trailing odd byte is dropped (backend should send even length)
        except requests.RequestException as exc:
            raise RuntimeError(f"MossTTSRealtime streaming failed: {exc}") from exc

        if not got_audio:
            raise RuntimeError("MossTTSRealtime returned no audio data.")

    def synthesize(self, text: str) -> bytes:
        return b"".join(self.synthesize_stream(text))

    @property
    def sample_rate(self) -> int:
        """Output sample rate (after resampling if configured)."""
        return self._sample_rate

    async def async_synthesize(self, text: str) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.synthesize, text)

    def set_voice(self, voice_names: list[str]) -> None:
        if not voice_names:
            return
        name_or_path = voice_names[0]
        if self._voice_path_map and name_or_path in self._voice_path_map:
            self.prompt_audio = self._voice_path_map[name_or_path]
        else:
            self.prompt_audio = name_or_path
