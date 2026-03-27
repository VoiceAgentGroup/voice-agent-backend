"""Voxtral ASR implementation using vLLM Realtime API.

This module provides a simple wrapper around a vLLM Realtime ASR service
exposed via the OpenAI-compatible Realtime API:

  - Endpoint: ``ws://HOST:PORT/v1/realtime``
  - Audio format: base64-encoded PCM16 mono at 16 kHz
  - Protocol: input_audio_buffer.append / input_audio_buffer.commit /
              transcription.delta / transcription.done

The implementation is one-shot: for each ``recognize()`` call it:
  1. Opens a websocket connection
  2. Sends all audio bytes in a single ``input_audio_buffer.append`` event
  3. Sends ``input_audio_buffer.commit`` with ``final=true``
  4. Waits for ``transcription.done`` and returns the transcribed text

This is sufficient for xtalk's turn-based ASR (the streaming interface
is handled by the generic MockStreamRecognizer in ``speech.interfaces.ASR``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from queue import Queue, Empty
from typing import Optional

from ..interfaces import ASR
from ...log_utils import logger

try:  # websockets dependency (already used by TTS / Sherpa ASR)
    import websockets  # type: ignore

    _ws_import_error: Optional[Exception] = None
except Exception as e:  # pragma: no cover - dependency missing
    websockets = None  # type: ignore
    _ws_import_error = e


class VoxtralASR(ASR):
    """ASR wrapper for a vLLM-based Voxtral Realtime ASR service."""

    TARGET_SAMPLE_RATE = 16000

    def __init__(
        self,
        *,
        url: str = "ws://localhost:8056/v1/realtime",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        request_timeout: float = 30.0,
    ) -> None:
        """
        Initialize the VoxtralASR client.

        Args:
            url: WebSocket URL of the vLLM realtime ASR server,
                 e.g. ``ws://localhost:8056/v1/realtime``.
            api_key: Deprecated; kept for backwards compatibility but ignored.
            model: Optional model name to send via ``session.update``.
            request_timeout: Overall timeout (seconds) for a single recognize().
        """
        if websockets is None:  # pragma: no cover - dependency missing
            raise RuntimeError(
                f"websockets is required for VoxtralASR: {_ws_import_error}"
            )
        self.url = url
        # Older websockets versions in this project do not support extra_headers,
        # and the typical local vLLM realtime deployment is unauthenticated, so
        # we currently ignore api_key and connect without custom headers.
        self.api_key = api_key
        self.model = model
        self.request_timeout = float(request_timeout)
        # Streaming state for per-session realtime websocket
        self._ws_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._audio_queue: "Queue[str]" = Queue()
        self._running: bool = False
        self._latest_text: str = ""
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public ASR interface
    # ------------------------------------------------------------------
    def recognize(self, audio: bytes) -> str:
        """
        One-shot recognition helper.

        For compatibility we reuse the streaming infrastructure:
        push the whole audio as a single chunk, then wait briefly for
        transcription.delta events and return the accumulated text.
        """
        if not audio:
            return ""
        try:
            self._ensure_session()
        except Exception as exc:
            logger.error("VoxtralASR recognize failed to ensure session: %s", exc)
            raise

        # Push a single chunk
        b64 = base64.b64encode(audio).decode("ascii")
        self._audio_queue.put(b64)

        # Wait a short time for the transcript to stabilize
        deadline = time.monotonic() + min(3.0, self.request_timeout)
        last_text = ""
        while time.monotonic() < deadline:
            with self._lock:
                current = self._latest_text
            if current and current == last_text:
                break
            last_text = current
            time.sleep(0.05)
        return last_text

    def recognize_stream(self, audio: bytes, *, is_final: bool = False) -> str:
        """
        True streaming interface using a long-lived websocket connection.

        - Each call enqueues the latest PCM chunk to be sent to the Voxtral
          Realtime server via input_audio_buffer.append.
        - The background websocket handler continuously receives
          transcription.delta events and appends them to an internal
          latest-text buffer.
        - This method returns the full accumulated transcript so far, so
          ASRManager can compute deltas between calls.
        """
        try:
            self._ensure_session()
        except Exception as exc:
            logger.error("VoxtralASR failed to ensure session in recognize_stream: %s", exc)
            return ""

        if audio:
            b64 = base64.b64encode(audio).decode("ascii")
            self._audio_queue.put(b64)

        # Snapshot current transcript
        with self._lock:
            text = self._latest_text

        # On final call we simply return the latest snapshot; ASRManager
        # will treat it as the final accumulated text for this turn.
        return text

    def reset(self) -> None:
        """Reset internal streaming state (MockStreamRecognizer if any)."""
        # Stop websocket thread and clear per-session streaming state.
        self._running = False
        # Join background thread so that the next turn starts with a fresh
        # websocket session (new session.created + session.update + commit).
        thread = self._ws_thread
        if thread and thread.is_alive():
            try:
                thread.join(timeout=1.0)
            except Exception:
                pass
        self._ws_thread = None
        self._loop = None

        # Drain any queued audio so it won't leak into the next turn.
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.task_done()
            except Empty:
                break

        # Clear last transcript snapshot.
        with self._lock:
            self._latest_text = ""

        mock_recognizer = getattr(self, "_mock_recognizer", None)
        if mock_recognizer is not None:
            mock_recognizer.reset()

    def clone(self) -> "VoxtralASR":
        """Clone the ASR instance with the same configuration."""
        return VoxtralASR(
            url=self.url,
            api_key=self.api_key,
            model=self.model,
            request_timeout=self.request_timeout,
        )

    # ------------------------------------------------------------------
    # Internal helpers: websocket session & handlers
    # ------------------------------------------------------------------
    def _ensure_session(self) -> None:
        """Ensure a background websocket session is running."""
        # If there's an existing thread but it's no longer running (or the
        # running flag was cleared), we start a fresh session for the next turn.
        if self._ws_thread and self._ws_thread.is_alive() and self._running:
            return

        if websockets is None:
            raise RuntimeError("websockets is required for VoxtralASR")

        def _run() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            self._running = True
            try:
                loop.run_until_complete(self._websocket_handler())
            except Exception as exc:  # pragma: no cover - best-effort logging
                logger.error("VoxtralASR websocket handler error: %s", exc)
            finally:
                self._running = False
                try:
                    loop.close()
                except Exception:
                    pass

        self._ws_thread = threading.Thread(target=_run, daemon=True)
        self._ws_thread.start()

    async def _websocket_handler(self) -> None:
        """Connect to Voxtral Realtime API and stream audio + transcription."""
        assert websockets is not None  # for type checkers

        while self._running:
            try:
                async with websockets.connect(self.url) as ws:  # type: ignore[arg-type]
                    # 1) session.created
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.request_timeout)
                        evt = json.loads(raw)
                        if evt.get("type") != "session.created":
                            logger.warning(
                                "VoxtralASR unexpected first event: %s", evt.get("type")
                            )
                    except Exception as exc:
                        logger.error(
                            "VoxtralASR failed to receive session.created: %s", exc
                        )
                        return

                    # 2) Optional session.update with model
                    if self.model:
                        try:
                            await ws.send(
                                json.dumps(
                                    {"type": "session.update", "model": self.model}
                                )
                            )
                        except Exception as exc:
                            logger.warning(
                                "VoxtralASR failed to send session.update: %s", exc
                            )

                    # 3) Initial commit to signal ready (same as demo client)
                    try:
                        await ws.send(
                            json.dumps({"type": "input_audio_buffer.commit"})
                        )
                    except Exception as exc:
                        logger.warning(
                            "VoxtralASR failed to send initial commit: %s", exc
                        )

                    async def _send_audio() -> None:
                        """Continuously send audio chunks from the queue."""
                        while self._running:
                            try:
                                chunk = await asyncio.get_event_loop().run_in_executor(
                                    None, lambda: self._audio_queue.get(timeout=0.1)
                                )
                            except Empty:
                                continue
                            try:
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "input_audio_buffer.append",
                                            "audio": chunk,
                                        }
                                    )
                                )
                            except Exception as exc:
                                logger.error(
                                    "VoxtralASR failed to send audio chunk: %s", exc
                                )
                                break

                    async def _receive_transcription() -> None:
                        """Receive transcription.delta events and update text."""
                        async for message in ws:
                            try:
                                data = json.loads(message)
                            except Exception:
                                logger.debug(
                                    "VoxtralASR received non-JSON message: %r",
                                    message,
                                )
                                continue
                            if data.get("type") == "transcription.delta":
                                delta = data.get("delta") or ""
                                if delta:
                                    with self._lock:
                                        self._latest_text += delta

                    await asyncio.gather(_send_audio(), _receive_transcription())

            except Exception as exc:
                logger.error("VoxtralASR websocket connection error: %s", exc)
                # Backoff a bit before retrying
                await asyncio.sleep(1.0)
            finally:
                # On exit, clear text for safety
                with self._lock:
                    self._latest_text = ""
                # Drain queue to avoid stale audio on reconnect
                while not self._audio_queue.empty():
                    try:
                        self._audio_queue.get_nowait()
                        self._audio_queue.task_done()
                    except Empty:
                        break
                # If running flag was cleared, stop the loop
                if not self._running:
                    break

