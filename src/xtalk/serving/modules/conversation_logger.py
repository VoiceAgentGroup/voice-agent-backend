# -*- coding: utf-8 -*-
"""
Conversation logger that records ASR inputs, LLM responses, tool calls, and errors
to date-organized log files.
"""

import os
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
from ..interfaces import Manager
from ..events import (
    ASRResultFinal,
    LLMAgentResponseFinish,
    ToolCallOccurred,
    ErrorOccurred,
    TurnLLMAgentStartRequested,
)
from ...log_utils import logger


class ConversationLogger(Manager):
    """Log conversation history to date-organized files."""

    def __init__(
        self,
        event_bus,
        session_id: str,
        pipeline,
        config: dict | None = None,
    ):
        self.event_bus = event_bus
        self.session_id = session_id
        self.pipeline = pipeline
        self.config: dict[str, Any] = config or {}
        
        # Base log directory
        self.log_base_dir = Path(self.config.get("log_dir", "/root/xtalk-dev/log"))
        self.log_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Track current turn state
        self._current_turn: Optional[Dict[str, Any]] = None
        self._tool_calls: List[Dict[str, Any]] = []
        self._turn_id: int = 0
        
    def _get_log_dir(self) -> Path:
        """Get log directory for current date (year/month/day)."""
        now = datetime.now()
        log_dir = (
            self.log_base_dir
            / str(now.year)
            / f"{now.month:02d}"
            / f"{now.day:02d}"
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir
    
    def _get_log_file_path(self) -> Path:
        """Get path to log.txt for current date."""
        return self._get_log_dir() / "log.txt"
    
    def _get_error_file_path(self) -> Path:
        """Get path to error.txt for current date."""
        return self._get_log_dir() / "error.txt"
    
    def _write_log(self, content: str) -> None:
        """Append content to log.txt."""
        try:
            log_file = self._get_log_file_path()
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(content)
                f.flush()
        except Exception as e:
            logger.error(f"Failed to write to log file: {e}")
    
    def _write_error(self, content: str) -> None:
        """Append content to error.txt."""
        try:
            error_file = self._get_error_file_path()
            with open(error_file, "a", encoding="utf-8") as f:
                f.write(content)
                f.flush()
        except Exception as e:
            logger.error(f"Failed to write to error file: {e}")
    
    def _format_turn_section(self, turn: Dict[str, Any]) -> str:
        """Format a conversation turn as a section in log.txt."""
        lines = []
        lines.append("=" * 80)
        lines.append(f"Turn #{turn.get('turn_id', '?')} - {turn.get('timestamp', '')}")
        lines.append("=" * 80)
        lines.append("")
        
        # ASR input
        asr_text = turn.get("asr_text", "")
        lines.append(f"ASR Input: {asr_text}")
        lines.append("")
        
        # Ignore status
        is_ignored = turn.get("is_ignored", False)
        lines.append(f"Ignored: {'Yes' if is_ignored else 'No'}")
        lines.append("")
        
        # LLM response (always record, even if ignored)
        llm_response = turn.get("llm_response", "")
        if llm_response:
            lines.append(f"LLM Response: {llm_response}")
            lines.append("")
        
        # Tool calls (only show if not ignored)
        if not is_ignored:
            tool_calls = turn.get("tool_calls", [])
            if tool_calls:
                lines.append(f"Tool Calls ({len(tool_calls)}):")
                for i, tool_call in enumerate(tool_calls, 1):
                    tool_name = tool_call.get("name", "unknown")
                    tool_args = tool_call.get("args", {})
                    lines.append(f"  {i}. {tool_name}")
                    if tool_args:
                        args_str = json.dumps(tool_args, ensure_ascii=False, indent=4)
                        lines.append(f"     Args: {args_str}")
                lines.append("")
            else:
                lines.append("Tool Calls: None")
                lines.append("")
        
        lines.append("")
        return "\n".join(lines)
    
    @Manager.event_handler(ASRResultFinal, priority=50)
    async def _on_asr_final(self, event: ASRResultFinal) -> None:
        """Record ASR final result and start a new turn."""
        asr_text = getattr(event, "text", "") or ""
        if not asr_text:
            return
        
        self._turn_id += 1
        self._current_turn = {
            "turn_id": self._turn_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "asr_text": asr_text,
            "is_ignored": False,
            "llm_response": "",
            "tool_calls": [],
        }
        self._tool_calls = []
    
    @Manager.event_handler(TurnLLMAgentStartRequested, priority=50)
    async def _on_llm_agent_start_requested(self, event: TurnLLMAgentStartRequested) -> None:
        """Record LLM agent start request (e.g., GUI Agent notifications)."""
        text = getattr(event, "text", "") or ""
        if not text:
            return
        
        # Only create a new turn if this is a GUI Agent notification
        # (regular ASR inputs are handled by ASRResultFinal)
        if text.startswith("[GUI Agent 通知]"):
            # If there's already a current turn, write it first
            if self._current_turn:
                if not self._current_turn.get("llm_response"):
                    self._current_turn["is_ignored"] = False
                    self._current_turn["llm_response"] = "[Incomplete - no LLM response]"
                log_content = self._format_turn_section(self._current_turn)
                self._write_log(log_content)
            
            # Start a new turn for GUI Agent notification
            self._turn_id += 1
            self._current_turn = {
                "turn_id": self._turn_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "asr_text": text,  # GUI notification is treated as input
                "is_ignored": False,
                "llm_response": "",
                "tool_calls": [],
            }
            self._tool_calls = []
    
    @Manager.event_handler(LLMAgentResponseFinish, priority=50)
    async def _on_llm_response_finish(self, event: LLMAgentResponseFinish) -> None:
        """Record LLM response finish."""
        if not self._current_turn:
            return
        
        llm_response = getattr(event, "text", "") or ""
        turn_id = getattr(event, "turn_id", 0)
        
        # Check if this is an ignore response (complete or partial)
        llm_response_stripped = llm_response.strip()
        is_ignored = (
            llm_response_stripped == "<ignore>"
            or llm_response_stripped.lower() == "<ignore>"
            or (llm_response_stripped.startswith("<ignore") and len(llm_response_stripped) <= len("<ignore>"))
        )
        
        self._current_turn["is_ignored"] = is_ignored
        self._current_turn["llm_response"] = llm_response
        self._current_turn["tool_calls"] = self._tool_calls.copy()
        
        # Write the turn to log file
        log_content = self._format_turn_section(self._current_turn)
        self._write_log(log_content)
        
        # Reset for next turn
        self._current_turn = None
        self._tool_calls = []
    
    @Manager.event_handler(ToolCallOccurred, priority=50)
    async def _on_tool_call(self, event: ToolCallOccurred) -> None:
        """Record tool call."""
        if not self._current_turn:
            return
        
        tool_name = getattr(event, "name", "")
        tool_args = getattr(event, "args", {})
        
        self._tool_calls.append({
            "name": tool_name,
            "args": tool_args if isinstance(tool_args, dict) else {},
        })
    
    @Manager.event_handler(ErrorOccurred, priority=50)
    async def _on_error(self, event: ErrorOccurred) -> None:
        """Record error to error.txt."""
        error_type = getattr(event, "error_type", "unknown")
        error_message = getattr(event, "error_message", "")
        component = getattr(event, "component", "unknown")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        error_content = f"[{timestamp}] {error_type} ({component})\n"
        error_content += f"Session: {self.session_id}\n"
        error_content += f"Message: {error_message}\n"
        error_content += "-" * 80 + "\n\n"
        
        self._write_error(error_content)
    
    async def shutdown(self) -> None:
        """Cleanup on shutdown."""
        # If there's an incomplete turn, write it
        if self._current_turn:
            # Mark as incomplete if no LLM response
            if not self._current_turn.get("llm_response"):
                self._current_turn["is_ignored"] = False
                self._current_turn["llm_response"] = "[Incomplete - no LLM response]"
            
            log_content = self._format_turn_section(self._current_turn)
            self._write_log(log_content)
            self._current_turn = None
