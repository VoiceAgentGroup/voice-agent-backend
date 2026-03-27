# -*- coding: utf-8 -*-
"""
Session-level latency tracker with clock synchronization support.

Captured metrics:
1. network_latency: frontend VAD start → backend VAD start (clock-synced)
2. asr_latency: backend VAD end → ASR final result
3. turn_taking_latency: ASR final → turn-taking detection result
4. llm_first_token: turn-taking detection → first LLM chunk/tool call
5. llm_sentence: turn-taking detection → first synthesizable LLM sentence
6. tts_first_chunk: sentence ready → first TTS audio chunk
7. e2e_latency: VAD end → first TTS chunk

Clock sync (NTP-style):
- Ping/pong heartbeats to estimate RTT and offset
- Keep last ~5 samples using median for stability
- Correct network latency with measured offset

Publishes `LatencyMetricsUpdated` for the OutputGateway to forward to clients.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from ..event_bus import EventBus
from ..events import (
    VADSpeechStart,
    VADSpeechEnd,
    ASRResultFinal,
    LLMFirstChunk,
    LLMFirstSentence,
    TTSChunkGenerated,
    LatencyMetricsUpdated,
    WebSocketMessageReceived,
    ClockSyncReceived,
    TurnTakingDetected,
    TurnASRStartRequested,
    TurnASREndRequested,
    TurnLLMAgentStartRequested,
    TurnTTSStartRequested,
    TTSStarted,
)
from ..interfaces import EventListenerMixin, Manager
from ...log_utils import logger


class LatencyManager(EventListenerMixin):
    """Per-session latency tracker that listens to VAD/ASR/LLM/TTS events."""

    def __init__(
        self, event_bus: EventBus, session_id: str, config: dict[str, Any] | None = None
    ) -> None:
        # Session metadata
        self.event_bus = event_bus
        self.session_id = session_id
        self.config: dict[str, Any] = config or {}

        # Timestamp bookkeeping (seconds)
        self._frontend_vad_start_ts: Optional[float] = (
            None  # t0_front: frontend VAD start timestamp
        )
        self._backend_vad_start_ts: Optional[float] = (
            None  # t0_back: backend VAD start timestamp
        )

        self._backend_vad_end_recv_ts: Optional[float] = None

        self._vad_end_ts: Optional[float] = None  # t1
        self._asr_final_ts: Optional[float] = None  # t2
        self._turn_taking_latency_ms: Optional[int] = None  # t2.5 (turn-taking detection)
        self._llm_first_token_ts: Optional[float] = None  # t3
        self._llm_sentence_ts: Optional[float] = None  # t4
        self._tts_started_ts: Optional[float] = None   # t4.5: TTSStarted (TTS session open)
        self._tts_first_chunk_ts: Optional[float] = None  # t5

        # Clock sync state
        self._clock_offset: Optional[float] = (
            None  # Offset in seconds: client_time - server_time
        )
        self._clock_sync_samples: list[float] = []  # Recent offset samples
        self._max_sync_samples: int = 5  # Keep last 5 samples

        # Prevent duplicate reports
        self._reported_for_turn: bool = False
        # Verbose end-to-end profiling (print-based)
        self._verbose_profile: bool = bool(self.config.get("verbose_profile", True))
        self._turn_seq: int = 0
        # Timeline marks for current turn (seconds)
        self._marks: dict[str, float] = {}
        self._mark_order: list[str] = []
        self._extra: dict[str, Any] = {}

    def _reset_turn_marks(self) -> None:
        self._marks = {}
        self._mark_order = []
        self._extra = {}

    def _mark(self, name: str, ts: float, **extra: Any) -> None:
        """Record a timestamp mark for this turn (first write wins)."""
        if name not in self._marks:
            self._marks[name] = ts
            self._mark_order.append(name)
        # Always update extras (latest wins)
        if extra:
            self._extra.update(extra)

        if not self._verbose_profile:
            return

        # Print single-line incremental trace
        base = self._marks.get("vad_end") or self._marks.get("asr_final") or ts
        rel_ms = (ts - base) * 1000.0
        print(
            f"[E2E profile] session={self.session_id} turn={self._turn_seq} "
            f"mark={name} ts={ts:.6f} rel_ms={rel_ms:.2f} extra={extra or {}}",
            flush=True,
        )

    def _print_turn_timeline(self) -> None:
        """Print a detailed per-turn timeline (deltas + cumulative)."""
        if not self._verbose_profile:
            return
        if not self._mark_order:
            return

        # Prefer vad_end as baseline; fallback to first mark
        t0 = self._marks.get("vad_end") or self._marks[self._mark_order[0]]
        prev_ts = None

        print("\n" + "-" * 78, flush=True)
        print(
            f"[E2E profile] session={self.session_id} turn={self._turn_seq} timeline",
            flush=True,
        )
        for name in self._mark_order:
            ts = self._marks[name]
            cum_ms = (ts - t0) * 1000.0
            if prev_ts is None:
                delta_ms = 0.0
            else:
                delta_ms = (ts - prev_ts) * 1000.0
            print(
                f"  - {name:20s}  +{delta_ms:8.2f} ms   cum={cum_ms:8.2f} ms   ts={ts:.6f}",
                flush=True,
            )
            prev_ts = ts
        if self._extra:
            print(f"  extra: {self._extra}", flush=True)
        print("-" * 78 + "\n", flush=True)

    def update_clock_offset(
        self, client_send_ts: float, server_recv_ts: float, client_recv_ts: float
    ) -> None:
        """
        Update the clock offset estimate using an NTP-style ping/pong exchange.

        client_send_ts = T1, server_recv_ts = T2, client_recv_ts = T4.
        Offset = T2 - (T1 + T4)/2 and we track a rolling median for stability.
        """
        # Round-trip time
        rtt = client_recv_ts - client_send_ts

        # NTP offset (server time minus client midpoint)
        offset = server_recv_ts - (client_send_ts + client_recv_ts) / 2.0

        # Store sample
        self._clock_sync_samples.append(offset)

        # Keep recent samples only
        if len(self._clock_sync_samples) > self._max_sync_samples:
            self._clock_sync_samples.pop(0)

        # Use median for robustness when enough samples exist
        if len(self._clock_sync_samples) >= 3:
            sorted_samples = sorted(self._clock_sync_samples)
            self._clock_offset = sorted_samples[len(sorted_samples) // 2]
        else:
            self._clock_offset = offset

    @Manager.event_handler(ClockSyncReceived, priority=50)
    async def _on_clock_sync_received(self, event: ClockSyncReceived) -> None:
        """Handle clock-sync events and update offset estimates."""
        self.update_clock_offset(
            event.client_send_ts, event.server_recv_ts, event.client_recv_ts
        )

    @Manager.event_handler(TurnASRStartRequested, priority=55)
    async def _on_turn_asr_start_requested(self, event: TurnASRStartRequested) -> None:
        self._mark("turn_asr_start_requested", event.timestamp)

    @Manager.event_handler(TurnASREndRequested, priority=55)
    async def _on_turn_asr_end_requested(self, event: TurnASREndRequested) -> None:
        self._mark("turn_asr_end_requested", event.timestamp)

    @Manager.event_handler(TurnLLMAgentStartRequested, priority=55)
    async def _on_turn_llm_start_requested(self, event: TurnLLMAgentStartRequested) -> None:
        self._mark(
            "turn_llm_start_requested",
            event.timestamp,
            llm_text_len=len(getattr(event, "text", "") or ""),
        )

    @Manager.event_handler(TurnTTSStartRequested, priority=55)
    async def _on_turn_tts_start_requested(self, event: TurnTTSStartRequested) -> None:
        self._mark("turn_tts_start_requested", event.timestamp)

    @Manager.event_handler(TTSStarted, priority=55)
    async def _on_tts_started(self, event: TTSStarted) -> None:
        # Record only the first TTSStarted per turn (ignore subsequent ones from paused/resumed)
        if self._tts_started_ts is None:
            self._tts_started_ts = event.timestamp
        self._mark("tts_started", event.timestamp)

    @Manager.event_handler(
        WebSocketMessageReceived,
        priority=60,
    )
    async def _on_websocket_message_received(
        self, event: WebSocketMessageReceived
    ) -> None:
        """Capture frontend-provided VAD start timestamps from WebSocket payloads."""
        try:
            import json

            message_data = json.loads(event.message)
            action = message_data.get("action") or message_data.get("type", "")

            # Capture frontend-provided VAD start timestamp
            if action == "vad_speech_start" and "timestamp" in message_data:
                # Convert milliseconds to seconds
                self._frontend_vad_start_ts = message_data["timestamp"] / 1000.0
                # Record backend receive time
                self._backend_vad_start_ts = event.timestamp
            if action == "vad_speech_end":
                self._backend_vad_end_recv_ts = event.timestamp
        except (json.JSONDecodeError, KeyError, TypeError):
            # Ignore malformed payloads
            pass

    @Manager.event_handler(VADSpeechStart, priority=50)
    async def _on_vad_start(self, event: VADSpeechStart) -> None:
        """Reset per-turn timing when VAD starts."""
        self._turn_seq += 1
        self._reset_turn_marks()
        self._vad_end_ts = None
        self._backend_vad_end_recv_ts = None
        self._asr_final_ts = None
        self._turn_taking_latency_ms = None
        self._llm_first_token_ts = None
        self._llm_sentence_ts = None
        self._tts_started_ts = None
        self._tts_first_chunk_ts = None
        self._reported_for_turn = False
        self._mark("vad_start", event.timestamp)

    @Manager.event_handler(VADSpeechEnd, priority=50)
    async def _on_vad_end(self, event: VADSpeechEnd) -> None:
        """Record backend VAD end timestamp (t1)."""
        self._vad_end_ts = event.timestamp
        self._mark("vad_end", event.timestamp)

    @Manager.event_handler(ASRResultFinal, priority=50)
    async def _on_asr_final(self, event: ASRResultFinal) -> None:
        """Record ASR completion timestamp (t2)."""
        self._asr_final_ts = event.timestamp
        self._mark(
            "asr_final",
            event.timestamp,
            asr_turn_id=getattr(event, "turn_id", None),
            asr_text_len=len(getattr(event, "text", "") or ""),
            semantic_tag=getattr(event, "semantic_tag", None),
        )

    @Manager.event_handler(TurnTakingDetected, priority=50)
    async def _on_turn_taking_detected(self, event: TurnTakingDetected) -> None:
        """Record turn-taking detection timestamp (t2.5)."""
        self._turn_taking_latency_ms = event.detected_latency_ms
        self._mark(
            "turn_taking_detected",
            event.timestamp,
            should_respond=getattr(event, "should_respond", None),
            detected_latency_ms=getattr(event, "detected_latency_ms", None),
            reason=getattr(event, "reason", None),
            semantic_tag=getattr(event, "semantic_tag", None),
        )

    @Manager.event_handler(LLMFirstChunk, priority=50)
    async def _on_llm_first_token(self, event: LLMFirstChunk) -> None:
        """Record LLM first token timestamp (t3)."""
        if self._llm_first_token_ts is None:
            self._llm_first_token_ts = event.timestamp
            self._mark("llm_first_chunk", event.timestamp)

    @Manager.event_handler(LLMFirstSentence, priority=50)
    async def _on_llm_sentence_ready(self, event: LLMFirstSentence) -> None:
        """Record LLM sentence-ready timestamp (t4)."""
        if self._llm_sentence_ts is None:
            self._llm_sentence_ts = event.timestamp
            self._mark("llm_first_sentence", event.timestamp)

    @Manager.event_handler(TTSChunkGenerated, priority=50)
    async def _on_tts_chunk_generated(self, event: TTSChunkGenerated) -> None:
        """Record TTS first chunk timestamp (t5) and compute latency metrics."""
        if self._reported_for_turn:
            return

        # Record TTS first chunk timestamp
        if self._tts_first_chunk_ts is None:
            self._tts_first_chunk_ts = event.timestamp
            self._mark("tts_first_chunk", event.timestamp)

        # Compute latencies (milliseconds)
        network_latency = 0
        asr_latency = 0
        llm_first_token = 0
        turn_taking_latency = 0
        llm_sentence = 0
        tts_first_chunk = 0
        tts_synthesis = 0
        e2e_latency = 0

        # 1. Network latency: backend VAD start - frontend VAD start (offset corrected)
        if self._frontend_vad_start_ts and self._backend_vad_start_ts:
            raw_latency = (
                self._backend_vad_start_ts - self._frontend_vad_start_ts
            ) * 1000.0
            if self._clock_offset is not None:
                corrected_latency = raw_latency - (self._clock_offset * 1000.0)
                network_latency = int(max(0.0, corrected_latency))
            else:
                network_latency = int(max(0.0, raw_latency))

        # 2. ASR latency: VAD end → ASR final
        vad_end_ts = self._backend_vad_end_recv_ts or self._vad_end_ts
        if vad_end_ts and self._asr_final_ts:
            asr_latency = int(
                max(0.0, (self._asr_final_ts - vad_end_ts) * 1000.0)
            )

        # 2.5. Turn-taking detection latency
        if self._asr_final_ts and self._turn_taking_latency_ms:
            turn_taking_latency = self._turn_taking_latency_ms

        # 3. LLM first-token latency: ASR final → LLM first token
        if self._asr_final_ts and self._llm_first_token_ts:
            llm_first_token = int(
                max(0.0, (self._llm_first_token_ts - self._asr_final_ts) * 1000.0)
            )

        # 4. LLM sentence latency: ASR final → first synthesizable sentence
        if self._asr_final_ts and self._llm_sentence_ts:
            llm_sentence = int(
                max(0.0, (self._llm_sentence_ts - self._asr_final_ts) * 1000.0)
            )

        # 5. TTS first-chunk latency: TTSStarted → first audio chunk
        #    This captures the full TTS overhead the user experiences after receiving
        #    the "start_tts" signal, including waiting for LLM to finish the first
        #    sentence plus the actual synthesis time.
        if self._tts_started_ts and self._tts_first_chunk_ts:
            tts_first_chunk = int(
                max(0.0, (self._tts_first_chunk_ts - self._tts_started_ts) * 1000.0)
            )

        # 5b. TTS synthesis latency (breakdown): sentence ready → first audio chunk
        if self._llm_sentence_ts and self._tts_first_chunk_ts:
            tts_synthesis = int(
                max(0.0, (self._tts_first_chunk_ts - self._llm_sentence_ts) * 1000.0)
            )

        # 6. End-to-end latency: VAD end → first TTS audio chunk generated (backend)
        if vad_end_ts and self._tts_first_chunk_ts:
            e2e_latency = int(
                max(0.0, (self._tts_first_chunk_ts - vad_end_ts) * 1000.0)
            )

        # Mark as reported for this turn
        self._reported_for_turn = True

        # Print detailed timeline at the end of the turn (first TTS chunk)
        self._print_turn_timeline()

        # Publish metrics event
        metrics_evt = LatencyMetricsUpdated(
            session_id=self.session_id,
            network_latency_ms=network_latency,
            asr_latency_ms=asr_latency,
            turn_taking_latency_ms=turn_taking_latency,
            llm_first_token_ms=llm_first_token,
            llm_sentence_ms=llm_sentence,
            tts_first_chunk_ms=tts_first_chunk,
            tts_synthesis_ms=tts_synthesis,
            e2e_latency_ms=e2e_latency,
        )
        await self.event_bus.publish(metrics_evt)

    async def shutdown(self):
        pass
