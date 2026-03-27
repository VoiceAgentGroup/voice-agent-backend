# -*- coding: utf-8 -*-
import asyncio
import json
import re
from typing import Any, Optional
from langchain_core.messages import ToolCall, AIMessage, HumanMessage
from ...log_utils import logger
from ..event_bus import EventBus
from ..events import (
    TurnLLMAgentStartRequested,
    TurnLLMAgentResumeRequested,
    TurnLLMAgentPauseRequested,
    TurnLLMAgentStopRequested,
    TurnTTSStartRequested,
    TurnTTSTextAppendRequested,
    TurnTTSStopRequested,
    TurnTTSPauseRequested,
    TurnTTSResumeRequested,
    TurnTTSFlushRequested,
    LLMAgentResponseUpdate,
    LLMAgentResponseFinish,
    ToolCallOccurred,
    ErrorOccurred,
    LLMModelSwitchRequested,
    LLMFirstChunk,
    GUIAgentResponse,
)
from ..interfaces import Manager
from ...pipelines import Pipeline


class LLMAgentManager(Manager):
    """Drive LLM agent generation and coordinate TTS streaming."""

    def __init__(
        self,
        event_bus: EventBus,
        session_id: str,
        pipeline: Pipeline,
        config: dict | None = None,
    ):
        self.event_bus = event_bus
        self.session_id = session_id
        self.pipeline = pipeline
        self.config: dict[str, Any] = config or {}
        self.llm_agent = pipeline.get_agent()

        self._llm_task: Optional[asyncio.Task] = None
        self._paused: bool = False
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._task_lock = asyncio.Lock()  # Prevent concurrent task creation

        self._turn_id = 0

    @Manager.event_handler(LLMModelSwitchRequested, priority=100)
    async def _handle_llm_model_switch(self, event: LLMModelSwitchRequested) -> None:
        """Handle runtime LLM model switch requests."""
        model_name = event.model_name
        base_url = event.base_url
        api_key = event.api_key
        extra_body = event.extra_body

        try:
            if hasattr(self.pipeline, "set_llm_model"):
                self.pipeline.set_llm_model(model_name, base_url, api_key, extra_body)
            else:
                logger.warning(
                    "Pipeline does not support set_llm_model - session: %s",
                    self.session_id,
                )
        except Exception as e:
            logger.error(
                "Failed to switch LLM model: %s - session: %s",
                e,
                self.session_id,
            )

    @Manager.event_handler(TurnLLMAgentStartRequested, priority=98)
    async def _handle_generation_request(
        self, event: TurnLLMAgentStartRequested
    ) -> None:
        """Start generation for a new turn."""
        text = event.text

        async with self._task_lock:
            await self._cancel_running_task()
            self._turn_id += 1
            self._llm_task = asyncio.create_task(self._generate_response(text))
            self._paused = False
            self._resume_event.set()

    @Manager.event_handler(TurnLLMAgentResumeRequested, priority=95)
    async def _handle_generation_resume(
        self, event: TurnLLMAgentResumeRequested
    ) -> None:
        """Resume a paused generation task."""
        if not self._llm_task or self._llm_task.done():
            return
        if self._paused:
            self._paused = False
            self._resume_event.set()
            await self.event_bus.publish(
                TurnTTSResumeRequested(session_id=self.session_id)
            )
        else:
            logger.warning(f"Try to resume not paused LLM generation")

    @Manager.event_handler(TurnLLMAgentPauseRequested, priority=96)
    async def _handle_generation_pause(self, event: TurnLLMAgentPauseRequested) -> None:
        """Pause the running generation task."""
        if not self._llm_task or self._llm_task.done():
            return
        if self._paused:
            logger.warning(f"Try to pause paused LLM generation")
            return
        self._paused = True
        self._resume_event.clear()
        await self.event_bus.publish(
            TurnTTSPauseRequested(
                session_id=self.session_id,
            )
        )

    @Manager.event_handler(TurnLLMAgentStopRequested, priority=95)
    async def _handle_generation_stop(self, event: TurnLLMAgentStopRequested) -> None:
        """Stop the running generation task and flush downstream components."""
        reason = event.reason
        await self._cancel_running_task()
        await self.event_bus.publish(
            TurnTTSStopRequested(
                session_id=self.session_id,
                reason=reason,
            ),
            wait_for_completion=True,
        )
        self._paused = False
        self._resume_event.set()

    async def _cancel_running_task(self) -> None:
        """Cancel any in-flight LLM generation task."""
        if self._llm_task and not self._llm_task.done():
            self._llm_task.cancel()
            try:
                await self._llm_task
            except asyncio.CancelledError:
                pass
        self._llm_task = None
        self._paused = False
        self._resume_event.set()

    def _parse_gui_action_string(self, action_str: str) -> dict:
        """Parse GUI action string like 'do(action="Launch", app="小红书")' into dict.
        
        Handles formats:
        - do(action="Launch", app="小红书")
        - do(action="Take_over", message="...")
        - Plain JSON string
        """
        action_str = action_str.strip()
        
        # Try JSON first
        try:
            return json.loads(action_str)
        except json.JSONDecodeError:
            pass
        
        # Try parsing do(...) format
        # Match: do(key="value", key2="value2", ...)
        do_match = re.match(r'^do\s*\((.*)\)$', action_str, re.DOTALL)
        if do_match:
            inner = do_match.group(1)
            result = {}
            
            # Match key="value" or key='value' patterns
            # Handle escaped quotes and nested content
            pattern = r'(\w+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|\'((?:[^\'\\]|\\.)*)\')'
            for match in re.finditer(pattern, inner):
                key = match.group(1)
                # Value is in group 2 (double quotes) or group 3 (single quotes)
                value = match.group(2) if match.group(2) is not None else match.group(3)
                # Unescape common escape sequences
                if value:
                    value = value.replace('\\"', '"').replace("\\'", "'").replace('\\n', '\n')
                result[key] = value
            
            if result:
                return result
        
        # If nothing worked, return raw string in a dict
        print(f"⚠️ Could not parse gui_action: {action_str[:100]}")
        return {"raw": action_str}

    async def _generate_response(self, text: str) -> None:
        """Invoke the LLM agent and trigger streaming TTS."""
        agent = self.llm_agent
        if not agent:
            logger.error("LLM agent not configured - session: %s", self.session_id)
            await self._publish_error("llm_not_configured", "LLM agent missing")
            return

        # Print LLM input for debugging
        print(f"\n{'='*60}", flush=True)
        print(f"🎯 LLM Turn #{self._turn_id} INPUT", flush=True)
        print(f"   Session: {self.session_id}", flush=True)
        print(f"   Text: {text}", flush=True)
        print(f"{'='*60}\n", flush=True)

        llm_input = {"content": text, "context": self.pipeline.context}
        try:
            await self._stream_tts(agent, llm_input)
        except asyncio.CancelledError:
            print(f"\n⚠️ LLM Turn #{self._turn_id} CANCELLED\n", flush=True)
            return
        except Exception as e:
            print(f"\n❌ LLM Turn #{self._turn_id} ERROR: {e}\n", flush=True)
            logger.error("LLM generation failed: %s - session: %s", e, self.session_id)
            await self._publish_error("llm_generation_error", str(e))
            return

    async def _stream_tts(self, agent: Any, llm_input: dict[str, Any]) -> None:
        """Stream agent output to TTS by appending chunks and flushing at the end."""
        text_for_tts_started = False
        first_chunk_generated = False
        accumulated_text = ""
        tool_call: ToolCall = None
        seen_tool_events: set[str] = set()
        ctx = self.pipeline.context
        stop_reason = "llm_finished"
        stream = agent.async_generate_stream(llm_input)
        iterator = stream.__aiter__()

        try:
            while True:
                if self._paused:
                    await self._resume_event.wait()
                    continue
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                if not first_chunk_generated:
                    first_chunk_generated = True
                    await self.event_bus.publish(
                        LLMFirstChunk(session_id=self.session_id)
                    )
                chunk_text = ""
                if isinstance(chunk, dict):
                    # Handle tool-call payloads emitted mid-stream
                    tool_call = chunk
                    await self._publish_tool_call(tool_call)
                else:
                    chunk_text = str(chunk)

                if not chunk_text:
                    continue
                accumulated_text += chunk_text
                
                # Check if response is <ignore> (complete or partial) - if so, skip TTS and remove turn from history
                accumulated_stripped = accumulated_text.strip()
                is_ignore = (
                    accumulated_stripped == "<ignore>" or 
                    accumulated_stripped.lower() == "<ignore>" or
                    accumulated_stripped.startswith("<ignore") and len(accumulated_stripped) <= len("<ignore>")
                )
                if is_ignore:
                    print(f"DEBUG: LLMAgentManager detected <ignore> response (complete or partial: '{accumulated_stripped}'), skipping TTS and removing turn from history", flush=True)
                    # Remove the last user message and AI response from agent's session history
                    agent = self.llm_agent
                    if agent and hasattr(agent, "session_history"):
                        history = agent.session_history
                        # Remove AI message (should be last)
                        if history and isinstance(history[-1], AIMessage):
                            history.pop()
                        # Remove user message (should be last now)
                        if history and isinstance(history[-1], HumanMessage):
                            history.pop()
                        print(f"DEBUG: Removed turn from agent history, length: {len(history)}", flush=True)
                    # Don't trigger TTS and exit early
                    stop_reason = "llm_ignored"
                    break
                
                await self._publish_llm_response_update(accumulated_text)

                if not text_for_tts_started:
                    await self.event_bus.publish(
                        TurnTTSStartRequested(
                            session_id=self.session_id,
                        ),
                        wait_for_completion=True,
                    )
                    text_for_tts_started = True
                await self.event_bus.publish(
                    TurnTTSTextAppendRequested(
                        session_id=self.session_id,
                        text=chunk_text,
                        reason="llm_stream",
                    ),
                )
        except asyncio.CancelledError:
            stop_reason = "llm_cancelled"
            raise
        except Exception as e:
            stop_reason = "llm_stream_error"
            logger.error("LLM stream failed: %s - session: %s", e, self.session_id)
            await self._publish_error("llm_stream_error", str(e))
        finally:
            # Print LLM output for debugging
            print(f"\n{'='*60}", flush=True)
            print(f"🎯 LLM Turn #{self._turn_id} OUTPUT", flush=True)
            print(f"   Session: {self.session_id}", flush=True)
            print(f"   Stop reason: {stop_reason}", flush=True)
            print(f"   Text for TTS started: {text_for_tts_started}", flush=True)
            print(f"   Output: {accumulated_text}", flush=True)
            print(f"{'='*60}\n", flush=True)

            if text_for_tts_started:
                await self.event_bus.publish(
                    TurnTTSFlushRequested(session_id=self.session_id)
                )
            
            # Always publish LLMAgentResponseFinish, even if ignored, so logger can record it
            await self._publish_llm_response_finish(accumulated_text)
            await iterator.aclose()

    async def _publish_llm_response_update(self, text: str) -> None:
        """Publish incremental LLM response updates."""
        await self.event_bus.publish(
            LLMAgentResponseUpdate(
                session_id=self.session_id, text=text, turn_id=self._turn_id
            )
        )

    async def _publish_llm_response_finish(self, text: str) -> None:
        """Publish final LLM response event."""
        await self.event_bus.publish(
            LLMAgentResponseFinish(
                session_id=self.session_id, text=text, turn_id=self._turn_id
            )
        )

    async def _publish_tool_call(self, tool_call: ToolCall) -> None:
        """Forward tool-call payloads to downstream consumers."""
        name = tool_call["name"]
        args = tool_call["args"]
        await self.event_bus.publish(
            ToolCallOccurred(
                session_id=self.session_id,
                name=str(name),
                args=dict(args),
            )
        )

    async def _publish_error(self, error_type: str, message: str) -> None:
        await self.event_bus.publish(
            ErrorOccurred(
                session_id=self.session_id,
                error_type=error_type,
                error_message=message,
                component="LLMAgentManager",
            )
        )

    # ==================== GUI Agent Feedback Handler ====================

    @Manager.event_handler(GUIAgentResponse, priority=90)
    async def _handle_gui_agent_response(self, event: GUIAgentResponse) -> None:
        """Handle GUI agent response - inform LLM based on response type and operation.
        
        Only generate voice response for: started, completed, failed, take_over
        Skip voice response for: step (just log it)
        """
        response_type = event.response_type
        task_id = event.task_id
        step = event.step
        operation = event.operation
        extra_params = event.extra_params
        thought = event.gui_agent_thought
        action = event.gui_action

        # Handle case where action/extra_params might be strings instead of dicts
        if isinstance(action, str):
            if action:
                action = self._parse_gui_action_string(action)
            else:
                action = {}

        if isinstance(extra_params, str):
            if extra_params:
                try:
                    extra_params = json.loads(extra_params)
                except json.JSONDecodeError as e:
                    print(f"⚠️ Failed to parse extra_params as JSON: {e}, raw value: {extra_params[:200]}")
                    extra_params = {}
            else:
                extra_params = {}

        instruction = extra_params.get("instruction", "") if extra_params else ""

        print(
            f"\n🔄 GUI agent response - session: {self.session_id}, type: {response_type}, operation: {operation}, task_id: {task_id}, step: {step}, extra_params: {extra_params}, thought: {thought}, action: {action}\n",
        )

        # Skip voice response for "step" and "started" types - just log progress
        if response_type in ["step", "started"]:
            action_desc = action.get("description", str(action)) if action else ""
            logger.debug(
                "GUI agent %s (no voice) - task_id: %d, step: %d, thought: %s, action: %s",
                response_type,
                task_id,
                step,
                thought,
                action_desc,
            )
            return

        # Build feedback message based on operation and response type
        # Only "completed", "failed", "take_over" trigger voice responses
        if operation == "stop_action":
            # Handle stop_action responses
            if response_type == "completed":
                feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 已停止: {thought or '操作已暂停'}"
            elif response_type == "failed":
                error_msg = action.get("error", thought) if action else thought
                feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 停止失败: {error_msg}"
            else:
                # Unknown type, skip
                return
        else:
            # Handle query operation responses
            if response_type == "completed":
                feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 已完成: {thought or instruction}"
            elif response_type == "failed":
                error_msg = action.get("error", thought) if action else thought
                feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 执行失败: {error_msg}"
            elif response_type == "canceled":
                # feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 已取消: {thought or '任务被取消'}"
                feedback_msg = None
            elif response_type == "take_over":
                # User assistance needed
                feedback_msg = f"[GUI Agent 通知] 任务#{task_id} 需要用户协助: {thought}"
            else:
                # Unknown type, skip
                return

        # Trigger LLM to respond to the user (voice response)
        if feedback_msg:
            await self._inject_gui_feedback_and_respond(feedback_msg)

    async def _inject_gui_feedback_and_respond(self, feedback_msg: str) -> None:
        """Inject GUI agent feedback into conversation and trigger LLM response.
        
        Note: This does NOT cancel ongoing tool calls. Tool calls should complete
        normally and return their results. GUI feedback is handled as a separate
        user message that triggers a new LLM response.
        """
        # Use lock to prevent race condition with user speech triggering new generation
        async with self._task_lock:
            # If there's a running task, wait for it to complete
            if self._llm_task and not self._llm_task.done():
                current_task = self._llm_task
                logger.debug(
                    "GUI feedback: waiting for current generation to complete - session: %s",
                    self.session_id,
                )
                # Release lock while waiting to allow user speech to take over if needed
                self._task_lock.release()
                try:
                    await current_task
                except Exception as e:
                    logger.warning(
                        "GUI feedback: current task failed - session: %s, error: %s",
                        self.session_id,
                        e,
                    )
                finally:
                    await self._task_lock.acquire()
                
                # After waiting, check if a NEW task was started (by user speech)
                # If so, skip this GUI feedback to avoid duplicate responses
                if self._llm_task is not current_task and self._llm_task and not self._llm_task.done():
                    logger.info(
                        "GUI feedback: skipping because user speech started new generation - session: %s",
                        self.session_id,
                    )
                    return

            # Inject the feedback as a user message (so LLM will respond to it)
            agent = self.llm_agent
            if not agent:
                logger.error(
                    "LLM agent not configured for GUI feedback - session: %s",
                    self.session_id,
                )
                return

            # Fix any orphaned tool calls before generating new response
            # This ensures conversation history is valid for the LLM API
            if hasattr(agent, "fix_orphaned_tool_calls"):
                agent.fix_orphaned_tool_calls()

            # Publish TurnLLMAgentStartRequested event to trigger generation
            # This ensures ConversationLogger can capture GUI Agent notifications
            await self.event_bus.publish(
                TurnLLMAgentStartRequested(
                    session_id=self.session_id,
                    text=feedback_msg,
                )
            )

    async def shutdown(self) -> None:
        await self._cancel_running_task()
