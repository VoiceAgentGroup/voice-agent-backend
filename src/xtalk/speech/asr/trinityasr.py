from __future__ import annotations

import base64
import io
import os
import wave
from typing import Any, Dict, Optional

import requests

from ..interfaces import ASR
from ...log_utils import logger


DEFAULT_TRINITY_PROMPT = (
    "请将以下对话转录为文本，使用 [S1] [S2] 等说话人标签，对于音频中的事件，使用 [event] 标签表示。"
    "富有情感的文本用<emotion>对应文本</emotion> 表示，使用 <ovl> 标签表示音频有部分重叠，<ins></ins> 标签表示音频有插入。"
    "自动检测音频的语言，说话人标签和 <ovl> <ins> 始终用英文，event 和 emotion 跟随音频语言。"
)


class TrinityASR(ASR):
    """
    Trinity ASR wrapper using the audio transcription REST API.

    This implementation follows the usage pattern in `trinityasr_example.py` and
    adapts it to the generic `ASR` interface used by xtalk.

    Inputs:
        - PCM 16 kHz mono bytes，会先打包成 WAV 再做 base64，
          相当于：
              with open("audio.wav", "rb") as f:
                  b64_str = base64.b64encode(f.read()).decode("utf-8")
                  audio_input = f"data:audio/wav;base64,{b64_str}"
    """

    TARGET_SAMPLE_RATE = 16000

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "moss-transcribe-diarize",
        base_url: str = "https://studio.mosi.cn",
        prompt: Optional[str] = DEFAULT_TRINITY_PROMPT,
        sampling_params: Optional[Dict[str, Any]] = None,
        request_timeout: float = 60.0,
        stream_chunk_secs: float = 2.0,
    ) -> None:
        """
        Initialize Trinity ASR client.

        Args:
            api_key: Trinity/Mosi API key. If omitted, falls back to
                environment variable `TRINITY_API_KEY`.
            model: Remote model name, defaults to "moss-transcribe-diarize".
            base_url: Service base URL, without trailing `/v1`.
            prompt: System prompt / instruction text; defaults to a Chinese
                diarization+event template copied from the example script.
            sampling_params: Optional generation parameters passed through to
                the backend (e.g. temperature, max_new_tokens).
            request_timeout: HTTP request timeout in seconds.
            stream_chunk_secs: Hint for how often to trigger streaming
                recognition (seconds of audio per request).
        """
        self.api_key = api_key or os.getenv("TRINITY_API_KEY")
        if not self.api_key:
            raise ValueError(
                "TrinityASR API key not provided. "
                "Set TRINITY_API_KEY or pass api_key explicitly."
            )

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.prompt = prompt or ""
        self.sampling_params: Dict[str, Any] = {
            "max_new_tokens": 1024,
            "temperature": 0.0,
        }
        if sampling_params:
            self.sampling_params.update(sampling_params)
        self.request_timeout = float(request_timeout)
        self.stream_chunk_secs = float(stream_chunk_secs)

    # ------------------------------------------------------------------
    # ASR interface
    # ------------------------------------------------------------------
    def recognize(self, audio: bytes) -> str:
        """
        One-shot recognition.

        The audio bytes are first wrapped into a WAV container in-memory,
        then base64-encoded and sent as a data URL to the
        `/v1/audio/transcriptions` endpoint.
        """
        if not audio:
            return ""

        audio_input = self._encode_audio_to_data_url(audio)
        payload: Dict[str, Any] = {
            "model": self.model,
            "audio_data": audio_input,
            "sampling_params": self.sampling_params,
        }
        if self.prompt:
            payload["text"] = self.prompt

        url = f"{self.base_url}/v1/audio/transcriptions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        print(f"[TrinityASR posting payload]: {payload.keys()}")
        try:
            resp = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.request_timeout,
            )
        except requests.RequestException as exc:
            logger.error("TrinityASR HTTP request failed: %s", exc)
            raise RuntimeError(f"TrinityASR request failed: {exc}") from exc

        if resp.status_code != 200:
            text_preview = resp.text[:200]
            logger.error(
                "TrinityASR transcription failed: HTTP %s %s",
                resp.status_code,
                text_preview,
            )
            raise RuntimeError(
                f"TrinityASR transcription failed: HTTP {resp.status_code} {text_preview}"
            )

        try:
            data = resp.json()
            print(f"TrinityASR valid JSON response: {data}")
        except ValueError as exc:
            print(f"TrinityASR invalid JSON response: {resp.text[:200]}")
            raise RuntimeError(
                f"TrinityASR invalid JSON response: {resp.text[:200]}"
            ) from exc

        return self._extract_text(data)

    def reset(self) -> None:
        """Stateless client; nothing to reset."""
        # Kept for interface compatibility; no internal streaming buffers used.
        pass

    def stream_chunk_bytes_hint(self) -> int | None:
        """Return the streaming trigger size in bytes."""
        secs = max(0.0, self.stream_chunk_secs)
        if secs <= 0.0:
            return None
        return int(self.TARGET_SAMPLE_RATE * 2 * secs)

    def clone(self) -> "TrinityASR":
        """Create a new TrinityASR sharing configuration."""
        return TrinityASR(
            api_key=self.api_key,
            model=self.model,
            base_url=self.base_url,
            prompt=self.prompt,
            sampling_params=dict(self.sampling_params),
            request_timeout=self.request_timeout,
            stream_chunk_secs=self.stream_chunk_secs,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _encode_audio_to_data_url(self, audio: bytes) -> str:
        """
        先把原始 PCM 写成 WAV（内存中完成，不落盘），
        再按 data:audio/wav;base64,... 的形式编码。

        等价逻辑为：
            with open('audio.wav', 'wb') as f:
                f.write(pcm_bytes_with_wav_header)
            with open('audio.wav', 'rb') as f:
                b64_str = base64.b64encode(f.read()).decode('utf-8')
        """
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self.TARGET_SAMPLE_RATE)
            wf.writeframes(audio)

        wav_bytes = buf.getvalue()
        b64 = base64.b64encode(wav_bytes).decode("utf-8")
        return f"data:audio/wav;base64,{b64}"

    def _extract_text(self, data: Any) -> str:
        """
        Extract transcript text from the service response.

        The exact schema may vary; try common fields and fall back to
        a stringified representation for debugging.
        """
        if not data:
            return ""

        # Common conventions: top-level "text" or "output_text"
        if isinstance(data, dict):
            if isinstance(data.get("text"), str):
                return data["text"]
            if isinstance(data.get("output_text"), str):
                return data["output_text"]

            # Nested data structures: look for likely transcript keys
            for key in ("data", "result", "choices"):
                value = data.get(key)
                if isinstance(value, dict):
                    inner = self._extract_text(value)
                    if inner:
                        return inner
                elif isinstance(value, list):
                    for item in value:
                        inner = self._extract_text(item)
                        if inner:
                            return inner

        return str(data)

