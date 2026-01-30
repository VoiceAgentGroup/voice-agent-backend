import asyncio
import copy
import json
import logging
import os
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Any, Optional

import websockets
from ..interfaces import TTS

logger = logging.getLogger(__name__)
from .seed_tts_protocols import (
    EventType,
    MsgType,
    finish_connection,
    finish_session,
    receive_message,
    start_connection,
    start_session,
    task_request,
)

DEFAULT_ENDPOINT = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
DEFAULT_ENCODING = "mp3"
DEFAULT_API_SAMPLE_RATE = 24000  # Sample rate requested from API (MP3)
DEFAULT_OUTPUT_SAMPLE_RATE = 48000  # Sample rate after FFmpeg conversion (PCM)


def _get_resource_id(voice_type: str) -> str:
    if voice_type.startswith("S_"):
        return "volc.megatts.default"
    return "volc.service_type.10029"


@dataclass
class _TTSOptions:
    appid: str
    access_token: str
    voice_type: str
    resource_id: str
    endpoint: str
    encoding: str
    api_sample_rate: int  # Sample rate for API request (MP3)
    enable_timestamp: bool
    disable_markdown_filter: bool
    speed_ratio: float = 1.0  # Speed multiplier (0.5-2.0, default 1.0)


class SeedTTS(TTS):
    """
    SeedTTS implementation for Xtalk with on-the-fly MP3 to PCM decoding using ffmpeg.
    Output: PCM 16bit mono, 48000Hz.
    """

    def __init__(
        self,
        voice_type: str = "S_001",  # Default voice
        appid: Optional[str] = None,
        access_token: Optional[str] = None,
        resource_id: Optional[str] = None,
        endpoint: str = DEFAULT_ENDPOINT,
        encoding: str = DEFAULT_ENCODING,
        api_sample_rate: int = DEFAULT_API_SAMPLE_RATE,
        enable_timestamp: bool = True,
        disable_markdown_filter: bool = False,
        voice_map: Optional[dict[str, str]] = None,
        speed_ratio: float = 1.0,  # Speed multiplier (0.5-2.0)
    ) -> None:
        self.appid = appid or os.environ.get("SEED_TTS_APPID")
        self.access_token = access_token or os.environ.get("SEED_TTS_ACCESS_TOKEN")
        if not self.appid or not self.access_token:
            raise ValueError(
                "Seed TTS credentials missing. Provide appid/access_token or set "
                "SEED_TTS_APPID and SEED_TTS_ACCESS_TOKEN."
            )

        self.voice_type = voice_type
        self.resource_id = resource_id or _get_resource_id(voice_type)
        self.endpoint = endpoint
        self.encoding = encoding
        self._api_sample_rate = api_sample_rate  # Rate for API request
        self._sample_rate = DEFAULT_OUTPUT_SAMPLE_RATE  # Output rate: 48kHz PCM
        self.enable_timestamp = enable_timestamp
        self.disable_markdown_filter = disable_markdown_filter
        self._speed_ratio = max(0.5, min(2.0, speed_ratio))  # Clamp to valid range

        # Voice name to voice_type mapping for set_voice()
        # Keys are normalized (lowercase, no spaces/dashes/underscores)
        self._voice_map: dict[str, str] = {}
        if voice_map:
            for name, voice_id in voice_map.items():
                normalized = name.lower().replace(" ", "").replace("-", "").replace("_", "")
                self._voice_map[normalized] = voice_id

        self._opts = _TTSOptions(
            appid=self.appid,
            access_token=self.access_token,
            voice_type=self.voice_type,
            resource_id=self.resource_id,
            endpoint=self.endpoint,
            encoding=self.encoding,
            api_sample_rate=self._api_sample_rate,
            enable_timestamp=self.enable_timestamp,
            disable_markdown_filter=self.disable_markdown_filter,
            speed_ratio=self._speed_ratio,
        )

    def clone(self) -> "SeedTTS":
        # Reconstruct original voice_map from normalized map
        original_voice_map = {v: v for v in self._voice_map.values()}  # Use voice_type as key
        # Actually preserve the original mapping structure
        cloned = SeedTTS(
            voice_type=self.voice_type,
            appid=self.appid,
            access_token=self.access_token,
            resource_id=self.resource_id,
            endpoint=self.endpoint,
            encoding=self.encoding,
            api_sample_rate=self._api_sample_rate,
            enable_timestamp=self.enable_timestamp,
            disable_markdown_filter=self.disable_markdown_filter,
            speed_ratio=self._speed_ratio,
        )
        # Copy the normalized voice map directly
        cloned._voice_map = self._voice_map.copy()
        return cloned

    def set_speed(self, speed: float) -> None:
        """
        Set the speech speed ratio.
        
        Args:
            speed: Speed multiplier (0.5-2.0). 1.0 is normal speed.
                   Values < 1.0 slow down, values > 1.0 speed up.
        """
        self._speed_ratio = max(0.5, min(2.0, speed))  # Clamp to valid range
        # Update options
        self._opts = _TTSOptions(
            appid=self.appid,
            access_token=self.access_token,
            voice_type=self.voice_type,
            resource_id=self.resource_id,
            endpoint=self.endpoint,
            encoding=self.encoding,
            api_sample_rate=self._api_sample_rate,
            enable_timestamp=self.enable_timestamp,
            disable_markdown_filter=self.disable_markdown_filter,
            speed_ratio=self._speed_ratio,
        )
        print(f"SeedTTS speed changed to: {self._speed_ratio:.2f}x")

    def set_voice(self, voice_names: list[str]) -> None:
        """
        Set the voice by name. Maps human-readable names to SeedTTS voice_type IDs.
        
        Args:
            voice_names: List of voice names (only first one is used).
                        Names are matched case-insensitively with spaces/dashes/underscores removed.
        """
        if not voice_names:
            logger.warning("set_voice called with empty voice_names")
            return

        voice_name = voice_names[0]
        normalized = voice_name.lower().replace(" ", "").replace("-", "").replace("_", "")

        # Check if it's in the voice map
        if normalized in self._voice_map:
            new_voice_type = self._voice_map[normalized]
        elif voice_name.startswith("S_") or voice_name.startswith("volc."):
            # Direct voice_type ID passed
            new_voice_type = voice_name
        else:
            logger.warning(
                f"Unknown voice name '{voice_name}'. Available: {list(self._voice_map.keys())}"
            )
            return

        # Update voice type only - keep original resource_id from config
        # (resource_id specifies the model like "seed-icl-2.0", not the voice)
        self.voice_type = new_voice_type

        # Update opts for new connections
        self._opts = _TTSOptions(
            appid=self.appid,
            access_token=self.access_token,
            voice_type=self.voice_type,
            resource_id=self.resource_id,  # Keep original resource_id
            endpoint=self.endpoint,
            encoding=self.encoding,
            api_sample_rate=self._api_sample_rate,
            enable_timestamp=self.enable_timestamp,
            disable_markdown_filter=self.disable_markdown_filter,
        )
        logger.info(f"SeedTTS voice changed to: {new_voice_type}")

    def synthesize(self, text: str) -> bytes:
        """Synchronous synthesis"""
        return asyncio.run(self.async_synthesize(text))

    async def async_synthesize(self, text: str, **kwargs: Any) -> bytes:
        """Async synthesis"""
        chunks = []
        async for chunk in self.async_synthesize_stream(text):
            chunks.append(chunk)
        return b"".join(chunks)

    async def async_synthesize_stream(
        self, text: str, **kwargs: Any
    ) -> AsyncIterator[bytes]:
        """Async streaming synthesis with FFmpeg decoding to PCM 48kHz"""
        if not text:
            return

        # Start FFmpeg process to decode MP3 stream to raw PCM (s16le, 48k, mono)
        # We pipe input from stdin (MP3 chunks) and read from stdout (PCM chunks)
        # Note: -v quiet must come BEFORE inputs/outputs in FFmpeg
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-v", "quiet",       # Suppress logs (global option, must come first)
            "-i", "pipe:0",      # Input from pipe
            "-f", "s16le",       # Output format: raw PCM 16-bit little-endian
            "-ac", "1",          # Channels: 1 (mono)
            "-ar", "48000",      # Sample rate: 48000 Hz
            "pipe:1",            # Output to pipe
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

        conn = _SeedWSConnection(self._opts, timeout=30.0)
        queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue()
        mp3_bytes_received = 0

        # Producer task: Connects to SeedTTS and feeds MP3 data to FFmpeg stdin
        # Uses two concurrent tasks for TRUE STREAMING:
        # 1. sender_task: sends text tokens to API
        # 2. writer_task: writes MP3 chunks to FFmpeg as they arrive
        async def producer():
            nonlocal mp3_bytes_received

            async def sender():
                """Send text tokens and signal session end."""
                try:
                    # Send text in chunks
                    CHUNK_SIZE = 8
                    for i in range(0, len(text), CHUNK_SIZE):
                        await conn.send_token(text[i : i + CHUNK_SIZE])
                        await asyncio.sleep(0)
                    # Signal we're done sending text
                    await conn.finish_current_session()
                except Exception as e:
                    logger.error(f"SeedTTS sender failed: {e}")

            async def writer():
                """Write MP3 chunks to FFmpeg as they arrive (true streaming)."""
                nonlocal mp3_bytes_received
                try:
                    while True:
                        item = await queue.get()
                        if item is None:  # End of stream
                            break
                        if isinstance(item, Exception):
                            logger.error(f"SeedTTS: Error from server: {item}")
                            break

                        mp3_bytes_received += len(item)
                        if process.stdin:
                            process.stdin.write(item)
                            await process.stdin.drain()
                except Exception as e:
                    logger.error(f"SeedTTS writer failed: {e}")

            try:
                logger.debug("SeedTTS: Connecting to WebSocket...")
                await conn.connect(queue=queue, timeout=10.0)
                logger.debug("SeedTTS: Starting session...")
                await conn.start_new_session(timeout=10.0)

                # Run sender and writer concurrently for true streaming
                # Writer processes audio chunks AS they arrive, not after sender finishes
                logger.debug("SeedTTS: Starting streaming (sender + writer concurrent)...")
                await asyncio.gather(sender(), writer())

                logger.debug(
                    f"SeedTTS: Finished writing {mp3_bytes_received} bytes of MP3 to FFmpeg"
                )

            except Exception as e:
                logger.error(f"SeedTTS producer failed: {e}", exc_info=True)
            finally:
                # Close inputs so FFmpeg knows stream ended
                if process.stdin:
                    try:
                        process.stdin.close()
                    except Exception:
                        pass
                await conn.aclose()

        producer_task = asyncio.create_task(producer())

        # Consumer loop: Read PCM chunks from FFmpeg stdout
        pcm_bytes_output = 0
        try:
            while True:
                # Read 4096 bytes (approx 42ms of audio at 48k/16bit/mono)
                data = await process.stdout.read(4096)
                if not data:
                    break
                pcm_bytes_output += len(data)
                yield data
        finally:
            logger.debug(
                f"SeedTTS: Output {pcm_bytes_output} bytes of PCM "
                f"(from {mp3_bytes_received} bytes MP3)"
            )
            # Ensure process is cleaned up
            if process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
            await process.wait()

            # Ensure producer task is done
            try:
                producer_task.cancel()
                await producer_task
            except asyncio.CancelledError:
                pass


class _SeedWSConnection:
    """
    SINGLE-READER websocket connection wrapper.
    """

    def __init__(self, opts: _TTSOptions, *, timeout: float):
        self._opts = opts
        self._timeout = timeout

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._closed = False

        self._queue: Optional[asyncio.Queue] = None

        self._reader_task: Optional[asyncio.Task] = None
        self._event_q: asyncio.Queue = asyncio.Queue()

        self._session_id: Optional[str] = None
        self._base_request: Optional[dict] = None

        self._session_finished_fut: Optional[asyncio.Future[None]] = None
        self._audio_pushed = False

    @property
    def audio_pushed(self) -> bool:
        return self._audio_pushed

    def reset_audio_marker(self) -> None:
        self._audio_pushed = False

    async def connect(self, *, queue: asyncio.Queue, timeout: float) -> None:
        if self._ws or self._closed:
            self._queue = queue
            return

        self._queue = queue

        headers = {
            "X-Api-App-Key": self._opts.appid,
            "X-Api-Access-Key": self._opts.access_token,
            "X-Api-Resource-Id": self._opts.resource_id,
            "X-Api-Connect-Id": str(uuid.uuid4()),
        }

        self._ws = await websockets.connect(
            self._opts.endpoint,
            additional_headers=headers,
            max_size=10 * 1024 * 1024,
            ping_interval=None,
        )

        # Build base request once
        self._base_request = {
            "user": {"uid": str(uuid.uuid4())},
            "namespace": "BidirectionalTTS",
            "req_params": {
                "speaker": self._opts.voice_type,
                "speed_ratio": self._opts.speed_ratio,  # Speed multiplier (0.5-2.0)
                "audio_params": {
                    "format": self._opts.encoding,
                    "sample_rate": self._opts.api_sample_rate,
                    "enable_timestamp": self._opts.enable_timestamp,
                },
                "additions": json.dumps(
                    {"disable_markdown_filter": self._opts.disable_markdown_filter}
                ),
            },
        }
        print(f"SeedTTS: speed ratio: {self._opts.speed_ratio}")

        # Start the single reader BEFORE we wait for events
        self._reader_task = asyncio.create_task(self._reader_loop())

        # Start connection (send only)
        await start_connection(self._ws)

        # Wait for ConnectionStarted via our queue (no recv here)
        await self._wait_event(EventType.ConnectionStarted, timeout=timeout)

    async def start_new_session(self, *, timeout: float) -> None:
        if not self._ws or self._closed:
            raise ConnectionError("Seed websocket not connected")

        self.reset_audio_marker()

        loop = asyncio.get_running_loop()
        self._session_finished_fut = loop.create_future()
        self._session_id = str(uuid.uuid4())

        req = copy.deepcopy(self._base_request)
        req["event"] = EventType.StartSession

        # send only
        await start_session(self._ws, json.dumps(req).encode(), self._session_id)

        # wait event (reader is the only recv)
        await self._wait_event(EventType.SessionStarted, timeout=timeout)

    async def send_token(self, token_text: str) -> None:
        if not self._ws or self._closed or not self._session_id:
            raise ConnectionError("Seed session not started")

        req = copy.deepcopy(self._base_request)
        req["event"] = EventType.TaskRequest
        req["req_params"]["text"] = token_text

        await task_request(self._ws, json.dumps(req).encode(), self._session_id)

    async def finish_current_session(self) -> None:
        if not self._ws or self._closed or not self._session_id:
            return
        await finish_session(self._ws, self._session_id)
        # Wait for session finished signal from server
        if self._session_finished_fut:
             await self._session_finished_fut

    async def _wait_event(self, event: EventType, *, timeout: float) -> None:
        end = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = end - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError()

            msg = await asyncio.wait_for(self._event_q.get(), timeout=remaining)

            if isinstance(msg, BaseException):
                raise msg

            if (
                getattr(msg, "type", None) == MsgType.FullServerResponse
                and getattr(msg, "event", None) == event
            ):
                return

    async def _reader_loop(self) -> None:
        assert self._ws is not None

        try:
            while not self._closed and self._ws:
                msg = await asyncio.wait_for(receive_message(self._ws), timeout=self._timeout)

                if msg.type == MsgType.AudioOnlyServer:
                    self._audio_pushed = True
                    if self._queue is not None:
                        await self._queue.put(msg.payload)
                    continue

                if msg.type == MsgType.FullServerResponse:
                    # push event into queue for awaiters
                    await self._event_q.put(msg)

                    # resolve session-finished future
                    if msg.event == EventType.SessionFinished:
                        if self._session_finished_fut and not self._session_finished_fut.done():
                            self._session_finished_fut.set_result(None)
                        self._session_id = None
                        
                        # Signal end of stream to consumer
                        if self._queue is not None:
                            await self._queue.put(None)

                    continue

        except asyncio.TimeoutError:
            err = TimeoutError(f"Seed websocket recv timed out after {self._timeout}s")
            if self._session_finished_fut and not self._session_finished_fut.done():
                self._session_finished_fut.set_exception(err)
            try:
                await self._event_q.put(err)
            except Exception:
                pass
            if self._queue:
                await self._queue.put(err)

        except Exception as e:
            if self._session_finished_fut and not self._session_finished_fut.done():
                self._session_finished_fut.set_exception(e)
            try:
                await self._event_q.put(e)
            except Exception:
                pass
            if self._queue:
                await self._queue.put(e)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._ws:
            try:
                await finish_connection(self._ws)
                try:
                    await self._wait_event(EventType.ConnectionFinished, timeout=5.0)
                except Exception:
                    pass
            except Exception:
                pass

            try:
                await self._ws.close()
            except Exception:
                pass

        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

        self._ws = None
        self._reader_task = None
