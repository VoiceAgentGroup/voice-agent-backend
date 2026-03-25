from __future__ import annotations

import asyncio
import threading
import time
import uuid
import queue
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, AsyncIterator

import numpy as np
import requests

from ..interfaces import TTS

try:
    import soxr  # type: ignore
except ImportError:
    soxr = None  # type: ignore

# Backend returns PCM s16le at this rate (see fast_api.py TARGET_SR / X-Audio-Sample-Rate)
MOSS_SERVER_SAMPLE_RATE = 24000


@dataclass
class _LiveSessionState:
    session_id: str
    audio_queue: "queue.Queue[Optional[bytes]]" = field(default_factory=queue.Queue)
    audio_thread: Optional[threading.Thread] = None
    error: Exception | None = None
    closed: bool = False


class MossTTSRealtime(TTS):
    """
    HTTP-based MOSS realtime TTS adapter.

    Session lifecycle
    -----------------
    A single ``_server_session_id`` (UUID) is created once per instance and
    reused for every streaming turn.  This avoids spawning a new server-side
    worker thread on every turn.

    * ``begin_streaming_turn()``  – calls ``/tts/session/start`` with
      ``new_turn=True``; the server atomically aborts any in-flight turn and
      starts a fresh one without recreating the session.
    * ``abort_streaming_turn()``  – calls ``/tts/session/abort`` (fast
      interrupt); the server session is kept alive for the next turn.
    * ``close_server_session()``  – shuts the server session down permanently;
      call this when the instance will no longer be used.

    ``synthesize_stream()`` / ``synthesize()`` use their own ephemeral
    per-call sessions and are unaffected by the persistent session above.
    """

    DEFAULT_URL = "http://127.0.0.1:8083"
    DEFAULT_CHUNK_SIZE = 4096
    DEFAULT_CONNECT_TIMEOUT = 10.0
    DEFAULT_READ_TIMEOUT = 600.0
    DEFAULT_SAMPLE_RATE = 48000
    DEFAULT_DELTA_CHUNK_CHARS = 10
    DEFAULT_PUSH_DELAY_SECONDS = 0.0

    def clone(self) -> "MossTTSRealtime":
        # Each clone gets a fresh _server_session_id via __init__ so clones
        # never share a server-side session with the original instance.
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
            delta_chunk_chars=self._delta_chunk_chars,
            push_delay_seconds=self._push_delay_seconds,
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
        delta_chunk_chars: int = DEFAULT_DELTA_CHUNK_CHARS,
        push_delay_seconds: float = DEFAULT_PUSH_DELAY_SECONDS,
        extra_payload: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.url = self._normalize_base_url(url)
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
        self._delta_chunk_chars = max(1, int(delta_chunk_chars))
        self._push_delay_seconds = max(0.0, float(push_delay_seconds))
        self._extra_payload: Dict[str, Any] = (
            extra_payload.copy() if extra_payload else {}
        )
        self._extra_headers: Dict[str, str] = (
            extra_headers.copy() if extra_headers else {}
        )
        self._turn_taking_flag = True
        # Persistent server-side session identifier.  Reused across turns so
        # the server worker thread is not recreated on every begin_streaming_turn().
        # close_server_session() (or __del__) must be called for final cleanup.
        self._server_session_id: str = str(uuid.uuid4())
        self._session_lock = threading.RLock()
        self._live_session: _LiveSessionState | None = None

    @staticmethod
    def _normalize_base_url(url: str) -> str:
        normalized = (url or "").strip().rstrip("/")
        if normalized.endswith("/tts/stream"):
            return normalized[: -len("/tts/stream")]
        if normalized.endswith("/tts/session/start"):
            return normalized[: -len("/tts/session/start")]
        return normalized

    def _endpoint(self, path: str) -> str:
        return f"{self.url}{path}"

    def _build_start_payload(self, session_id: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "session_id": session_id,
            "assistant_text": None,
            "user_text": self.user_text or None,
            "prompt_audio": self.prompt_audio,
            "user_audio": self.user_audio,
            "new_turn": True,
        }
        payload.update(self._extra_payload)
        return payload

    def _build_push_payload(
        self,
        session_id: str,
        text: str,
        *,
        is_final: bool,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "session_id": session_id,
            "text": text,
            "is_final": bool(is_final),
        }
        return payload

    @staticmethod
    def _iter_text_deltas(text: str, chunk_chars: int) -> Iterator[str]:
        text = text or ""
        step = max(1, int(chunk_chars))
        for idx in range(0, len(text), step):
            yield text[idx : idx + step]

    def _start_session(self, session_id: str, timeout: tuple[float, float]) -> None:
        resp = requests.post(
            self._endpoint("/tts/session/start"),
            json=self._build_start_payload(session_id),
            headers=self._extra_headers or None,
            timeout=timeout,
        )
        resp.raise_for_status()

    def _push_text(
        self,
        session_id: str,
        text: str,
        *,
        is_final: bool,
        timeout: tuple[float, float],
    ) -> None:
        resp = requests.post(
            self._endpoint("/tts/session/push"),
            json=self._build_push_payload(session_id, text, is_final=is_final),
            headers=self._extra_headers or None,
            timeout=timeout,
        )
        resp.raise_for_status()

    def _close_session(self, session_id: str, timeout: tuple[float, float]) -> None:
        resp = requests.post(
            self._endpoint("/tts/session/close"),
            json={"session_id": session_id},
            headers=self._extra_headers or None,
            timeout=timeout,
        )
        resp.raise_for_status()

    def _abort_session_http(self, session_id: str, timeout: tuple[float, float]) -> None:
        """Call the server's /tts/session/abort endpoint.

        This immediately sets the server-side stop_event so any ongoing
        generation loop exits on its next iteration, then queues an 'abort'
        command that closes the codec context and sends EOF to the audio
        stream.  The server session (worker thread) is kept alive.
        """
        resp = requests.post(
            self._endpoint("/tts/session/abort"),
            json={"session_id": session_id},
            headers=self._extra_headers or None,
            timeout=timeout,
        )
        resp.raise_for_status()

    def set_turn_taking_flag(self, is_new_turn: bool) -> None:
        self._turn_taking_flag = bool(is_new_turn)

    class _PushState:
        def __init__(self) -> None:
            self.error: Exception | None = None

    @property
    def supports_incremental_streaming(self) -> bool:
        return True

    def _push_text_worker(
        self,
        session_id: str,
        text: str,
        timeout: tuple[float, float],
        state: "MossTTSRealtime._PushState",
    ) -> None:
        try:
            deltas = list(self._iter_text_deltas(text, self._delta_chunk_chars))
            if not deltas:
                raise ValueError("Text for MossTTSRealtime synthesis cannot be empty.")

            for idx, delta in enumerate(deltas):
                self._push_text(
                    session_id,
                    delta,
                    is_final=idx == len(deltas) - 1,
                    timeout=timeout,
                )
                if self._push_delay_seconds > 0 and idx < len(deltas) - 1:
                    time.sleep(self._push_delay_seconds)
        except Exception as exc:
            state.error = exc
            try:
                self._close_session(session_id, timeout)
            except Exception:
                pass

    def _audio_reader_worker(
        self,
        session: _LiveSessionState,
        timeout: tuple[float, float],
    ) -> None:
        resampler = None
        try:
            with requests.get(
                self._endpoint(f"/tts/session/{session.session_id}/audio"),
                headers=self._extra_headers or None,
                stream=True,
                timeout=timeout,
            ) as resp:
                resp.raise_for_status()
                server_sample_rate = int(
                    resp.headers.get(
                        "X-Audio-Sample-Rate", str(MOSS_SERVER_SAMPLE_RATE)
                    )
                )
                buffer = b""
                for chunk in resp.iter_content(chunk_size=self._chunk_size):
                    if not chunk:
                        continue
                    buffer += chunk
                    n_samples = len(buffer) // 2
                    if n_samples == 0:
                        continue
                    keep = n_samples * 2
                    use, buffer = buffer[:keep], buffer[keep:]
                    audio_float = self._pcm_s16le_to_float32(use)
                    out_float = self._resample_float32(
                        audio_float, server_sample_rate, self._sample_rate
                    )
                    if out_float.size > 0:
                        session.audio_queue.put(self._float32_to_pcm_s16le(out_float))
        except Exception as exc:
            session.error = exc
        finally:
            session.audio_queue.put(None)

    def begin_streaming_turn(self) -> None:
        """Start a new streaming turn, interrupting any previous one.

        The persistent ``_server_session_id`` is reused so the server worker
        thread is not recreated.  Passing ``new_turn=True`` in the start
        payload causes the server to atomically abort the old turn (if any)
        and begin the new one.

        Local state: the old ``_LiveSessionState`` is invalidated so that the
        asyncio consumer (``async_iter_streaming_audio``) unblocks quickly
        when the server sends EOF to the old audio stream.
        """
        timeout = (self._connect_timeout, self._read_timeout)
        with self._session_lock:
            # Invalidate the old local session immediately so the asyncio task
            # stops reading from it as soon as the server sends EOF.
            old_session = self._live_session
            if old_session is not None and not old_session.closed:
                old_session.closed = True
                # Unblock any thread waiting on the old audio queue right now;
                # the server will also send EOF but this is belt-and-suspenders.
                try:
                    old_session.audio_queue.put_nowait(None)
                except Exception:
                    pass

            # Reuse the persistent server session.  new_turn=True in the
            # payload triggers the server-side abort+restart atomically.
            session = _LiveSessionState(session_id=self._server_session_id)
            self._start_session(session.session_id, timeout)
            session.audio_thread = threading.Thread(
                target=self._audio_reader_worker,
                args=(session, timeout),
                daemon=True,
            )
            session.audio_thread.start()
            self._live_session = session

    def append_streaming_text(self, text: str, *, is_final: bool = False) -> None:
        timeout = (self._connect_timeout, self._read_timeout)
        with self._session_lock:
            session = self._live_session
            if session is None or session.closed:
                raise RuntimeError("No active MossTTSRealtime streaming turn.")
        deltas = list(self._iter_text_deltas(text, self._delta_chunk_chars))
        if not deltas and not is_final:
            return
        if not deltas and is_final:
            self._push_text(session.session_id, "", is_final=True, timeout=timeout)
            return

        for idx, delta in enumerate(deltas):
            last_delta = idx == len(deltas) - 1
            self._push_text(
                session.session_id,
                delta,
                is_final=is_final and last_delta,
                timeout=timeout,
            )
            if self._push_delay_seconds > 0 and not (is_final and last_delta):
                time.sleep(self._push_delay_seconds)

    def iter_streaming_audio(self) -> Iterator[bytes]:
        with self._session_lock:
            session = self._live_session
            if session is None:
                raise RuntimeError("No active MossTTSRealtime streaming turn.")
        while True:
            item = session.audio_queue.get()
            if item is None:
                break
            yield item
        if session.error is not None:
            raise RuntimeError(
                f"MossTTSRealtime audio stream failed: {session.error}"
            ) from session.error

    async def async_iter_streaming_audio(self) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        iterator = self.iter_streaming_audio()
        try:
            while True:
                def safe_next():
                    try:
                        return next(iterator)
                    except StopIteration:
                        return None

                chunk = await loop.run_in_executor(None, safe_next)
                if chunk is None:
                    break
                yield chunk
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def abort_streaming_turn(self) -> None:
        """Interrupt the current streaming turn as fast as possible.

        Calls ``/tts/session/abort`` on the server so the server-side
        stop_event is set immediately — the generation loop exits on its next
        iteration and an EOF sentinel is pushed to the HTTP audio stream.

        The server session (worker thread) is intentionally *kept alive* so
        the next ``begin_streaming_turn()`` can reuse it without the overhead
        of creating a new worker.  Call ``close_server_session()`` when the
        instance itself is being torn down.

        Also unblocks the local ``audio_queue`` so any asyncio consumer that
        is blocked in ``run_in_executor`` returns immediately without waiting
        for the network.
        """
        with self._session_lock:
            session = self._live_session
            if session is None:
                return
            self._live_session = None
            if session.closed:
                return
            session.closed = True

        timeout = (self._connect_timeout, self._read_timeout)
        # Fast server-side interrupt (keeps server session alive).
        try:
            self._abort_session_http(self._server_session_id, timeout)
        except Exception:
            pass
        # Immediately unblock any thread/coroutine waiting on the local queue.
        try:
            session.audio_queue.put_nowait(None)
        except Exception:
            pass
        # Give the audio reader thread a short window to notice the EOF; we do
        # NOT join for the full read_timeout since that would defeat the purpose
        # of fast interruption.
        if session.audio_thread is not None and session.audio_thread.is_alive():
            session.audio_thread.join(timeout=0.3)

    def close_server_session(self) -> None:
        """Permanently shut down the server-side session.

        Should be called when the ``MossTTSRealtime`` instance will no longer
        be used (e.g., in ``TTSManager.shutdown()`` or when the pipeline is
        torn down).  After this call, ``begin_streaming_turn()`` will fail
        because the server session no longer exists.
        """
        with self._session_lock:
            old_session = self._live_session
            if old_session is not None and not old_session.closed:
                old_session.closed = True
                try:
                    old_session.audio_queue.put_nowait(None)
                except Exception:
                    pass
            self._live_session = None

        timeout = (self._connect_timeout, self._read_timeout)
        try:
            self._close_session(self._server_session_id, timeout)
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close_server_session()
        except Exception:
            pass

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

    @staticmethod
    def _resample_float32(audio_float: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        if src_sr == dst_sr:
            return audio_float
        if soxr is not None:
            return soxr.resample(audio_float, src_sr, dst_sr).astype(np.float32)

        src = np.asarray(audio_float, dtype=np.float32).reshape(-1)
        if src.size == 0:
            return src
        src_idx = np.arange(src.shape[0], dtype=np.float32)
        dst_len = max(1, int(round(src.shape[0] * float(dst_sr) / float(src_sr))))
        dst_idx = np.linspace(0, max(0, src.shape[0] - 1), dst_len, dtype=np.float32)
        return np.interp(dst_idx, src_idx, src).astype(np.float32)

    def synthesize_stream(
        self, text: str, chunk_timeout: Optional[float] = None
    ) -> Iterable[bytes]:
        if not text or not text.strip():
            raise ValueError("Text for MossTTSRealtime synthesis cannot be empty.")

        read_timeout = (
            self._read_timeout if chunk_timeout is None else float(chunk_timeout)
        )
        timeout = (self._connect_timeout, read_timeout)
        got_audio = False
        session_id = str(uuid.uuid4())
        push_state = self._PushState()
        push_thread: threading.Thread | None = None
        buffer = b""

        try:
            self._start_session(session_id, timeout)

            push_thread = threading.Thread(
                target=self._push_text_worker,
                args=(session_id, text, timeout, push_state),
                daemon=True,
            )
            push_thread.start()

            with requests.get(
                self._endpoint(f"/tts/session/{session_id}/audio"),
                headers=self._extra_headers or None,
                stream=True,
                timeout=timeout,
            ) as resp:
                resp.raise_for_status()
                server_sample_rate = int(
                    resp.headers.get(
                        "X-Audio-Sample-Rate", str(MOSS_SERVER_SAMPLE_RATE)
                    )
                )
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
                    out_float = self._resample_float32(
                        audio_float, server_sample_rate, self._sample_rate
                    )
                    if out_float.size > 0:
                        yield self._float32_to_pcm_s16le(out_float)
                # Trailing odd byte is dropped (backend should send even length)
        except requests.RequestException as exc:
            raise RuntimeError(f"MossTTSRealtime streaming failed: {exc}") from exc
        finally:
            try:
                self._close_session(session_id, timeout)
            except Exception:
                pass
            if push_thread is not None:
                push_thread.join(timeout=1.0)

        if push_state.error is not None:
            raise RuntimeError(
                f"MossTTSRealtime text push failed: {push_state.error}"
            ) from push_state.error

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
