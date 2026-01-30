# -*- coding: utf-8 -*-
"""
TurnTakingManager

Mediator that subscribes to core events (VAD/ASR/TTS/etc.) and dispatches turn
control events to keep modules decoupled while preserving the public event API.
"""

from typing import Any

from ..event_bus import EventBus
from ..interfaces import Manager
from ..events import (
    # Original events
    ASRResultFinal,
    VADSpeechStart,
    VADSpeechEnd,
    VerificationResult,
    TTSStarted,
    TTSPlaybackFinished,
    # Mediator turn-control events
    TurnLLMAgentResumeRequested,
    TurnLLMAgentStopRequested,
    TurnLLMAgentPauseRequested,
    TurnLLMAgentStartRequested,
    TurnASRResetRequested,
    TurnASRStartRequested,
    TurnASREndRequested,
    TurnASRFlushRequested,
)
from ..events import ASRStableSegmentReady


class TurnTakingManager(Manager):
    """Mediator coordinating ASR/TTS/LLM turn transitions."""

    def __init__(
        self, event_bus: EventBus, session_id: str, config: dict[str, Any] | None = None
    ):
        self.event_bus = event_bus
        self.session_id = session_id
        # Per-session config
        self.config: dict[str, Any] = config or {}

        # Simultaneous-generation mode
        self._sim_gen: bool = bool(self.config.get("sim_gen", False))
        # Track whether LLM/TTS started for sim-gen
        self._sim_tts_started: bool = False
        self._sim_partial_text: str = ""

    @Manager.event_handler(
        VADSpeechStart,
        priority=95,
        enabled_if=lambda mgr: not mgr._sim_gen,
    )
    async def _on_vad_start(self, _event: VADSpeechStart) -> None:
        """VAD start: pause LLM and notify ASR to start."""
        # await self.event_bus.publish(
        #     TurnLLMAgentPauseRequested(
        #         session_id=self.session_id,
        #     ),
        #     wait_for_completion=True,
        # )
        await self.event_bus.publish(TurnASRStartRequested(session_id=self.session_id))

    @Manager.event_handler(VADSpeechEnd, priority=95)
    async def _on_vad_end(self, _event: VADSpeechEnd) -> None:
        """VAD end: either flush ASR segments (sim-gen) or finalize the turn."""
        print(f"[TurnTaking] VAD end--------------------------------------------", flush=True)
        if getattr(self, "_sim_gen", False):

            await self.event_bus.publish(
                TurnASRFlushRequested(session_id=self.session_id, reason="vad_end")
            )
        else:
            await self.event_bus.publish(
                TurnASREndRequested(session_id=self.session_id)
            )

    @Manager.event_handler(
        VADSpeechStart,
        priority=95,
        enabled_if=lambda mgr: mgr._sim_gen,
    )
    async def _on_vad_start_sim(self, _event: VADSpeechStart) -> None:
        """Sim-gen: VAD start only triggers ASR (TTS keeps running)."""

        self._sim_tts_started = False
        self._sim_partial_text = ""
        await self.event_bus.publish(TurnASRStartRequested(session_id=self.session_id))

    @Manager.event_handler(
        ASRStableSegmentReady,
        priority=92,
        enabled_if=lambda mgr: mgr._sim_gen,
    )
    async def _on_stable_segment(self, event: ASRStableSegmentReady) -> None:
        """Sim-gen: feed stable ASR segment into TTS/LLM."""
        seg = getattr(event, "text", "") or ""
        if not seg:
            return
        self._sim_partial_text += seg
        if not self._sim_tts_started:
            self._sim_tts_started = True

            await self.event_bus.publish(
                TurnLLMAgentStartRequested(
                    session_id=self.session_id,
                    text=self._sim_partial_text,
                )
            )
        else:

            await self.event_bus.publish(
                TurnLLMAgentResumeRequested(
                    session_id=self.session_id,
                    text=self._sim_partial_text,
                )
            )

    @Manager.event_handler(ASRResultFinal, priority=98)
    async def _on_asr_final(self, event: ASRResultFinal) -> None:
        """ASR final result triggers LLM generation.
        
        When turn_detection_enabled is True in ASRManager config, the turn detection
        happens before ASR finalization and TurnTakingDetected is already published.
        This handler uses the semantic_tag from ASRResultFinal to decide whether to respond.
        """
        text = getattr(event, "text", "") or ""
        display = getattr(event, "display_text", "") or ""
        semantic_tag = getattr(event, "semantic_tag", "<complete>") or "<complete>"
        talker = getattr(event, "talker", "") or ""
        talkers_text = extract_talkers_text(text, talker)
        # Debug: log what we received
        print(
            f"[TurnTaking] ASRResultFinal text='{text}', semantic_tag='{semantic_tag}', talker='{talker}', talkers_text='{talkers_text}'",
            flush=True,
        )

        if not text:
            return
        
        # Use the semantic_tag from ASRResultFinal to decide
        # <complete> = user finished, respond
        # <backchannel> = non-substantive utterance, don't respond
        # <incomplete>/<wait> should not reach here if turn detection is enabled
        should_respond = semantic_tag == "<complete>"
        
        if not should_respond:
            print(f"[TurnTaking] Not responding, semantic_tag='{semantic_tag}', text='{text}', talkers_text='{talkers_text}'", flush=True)
            return
        
        # Stop any existing LLM/TTS before starting new generation
        await self.event_bus.publish(
            TurnLLMAgentStopRequested(
                session_id=self.session_id,
                reason="new_turn_starting",
            ),
            wait_for_completion=True,
        )
        
        await self.event_bus.publish(
            TurnLLMAgentStartRequested(
                session_id=self.session_id,
                text=talkers_text,
            )
        )

    @Manager.event_handler(
        VerificationResult,
        priority=90,
        enabled_if=lambda mgr: not mgr._sim_gen,
    )
    async def _on_verification_result(self, event: VerificationResult) -> None:
        """Handle verification result.
        
        Note: We no longer stop LLM/TTS on valid verification here.
        The turn-taking detection in _on_asr_final will decide whether to
        start a new response. If turn-taking returns False, existing TTS
        should continue playing uninterrupted.
        """
        if not event.is_valid:
            # Invalid verification: resume paused LLM if any
            await self.event_bus.publish(
                TurnLLMAgentResumeRequested(
                    session_id=self.session_id,
                ),
                wait_for_completion=True,
            )
        # If is_valid=True, do nothing - let turn-taking detection decide

    @Manager.event_handler(
        TTSStarted,
        priority=85,
        enabled_if=lambda mgr: not mgr._sim_gen,
    )
    async def _on_llm_agent_response_update(self, _event: TTSStarted) -> None:
        """When TTS starts outputting, request ASR reset."""
        await self.event_bus.publish(TurnASRResetRequested(session_id=self.session_id))

    @Manager.event_handler(
        TTSPlaybackFinished,
        priority=85,
        enabled_if=lambda mgr: not mgr._sim_gen,
    )
    async def _on_tts_playback_finished(self, _event: TTSPlaybackFinished) -> None:
        """Frontend playback finished – stop LLM agent to clean up."""
        await self.event_bus.publish(
            TurnLLMAgentStopRequested(
                session_id=self.session_id,
                reason="playback_finished",
            )
        )

    async def shutdown(self):
        pass


def extract_talkers_text(text: str, talker:str | None = None) -> str:
    import re
    "text be like : [S1] Hello, [S2] how are you? [S1] I'm fine, thank you."
    "return the text of the talker like if talker is S1, return 'Hello, I'm fine, thank you.'."
    if talker is None or talker == "":
        return text
    pattern = rf"\[{re.escape(talker)}\]\s*(.*?)(?=\s*\[[A-Z]\d+\]|\s*$)"
    
    matches = re.findall(pattern, text, flags=re.DOTALL)
    
    # 清理并拼接
    parts = [m.strip() for m in matches if m.strip()]
    return " ".join(parts)