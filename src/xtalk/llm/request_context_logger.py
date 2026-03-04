# -*- coding: utf-8 -*-
"""
Write full LLM request context (exact payload sent to upstream API) into
date-organized log files under /root/xtalk-dev/log/YYYY/MM/DD/log.txt.

This is intentionally file-based (not python logging) so it can be reviewed as a
single conversation record alongside ASR/LLM/tool logs.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    # Optional import: only needed when serializing LangChain messages
    from langchain_core.messages import (  # type: ignore
        AIMessage,
        BaseMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )
except Exception:  # pragma: no cover
    AIMessage = HumanMessage = SystemMessage = ToolMessage = BaseMessage = object  # type: ignore


_LOCK = threading.Lock()


@dataclass(frozen=True)
class LLMRequestLogItem:
    timestamp: str
    provider: str
    model: str
    mode: str  # "stream" | "non_stream"
    payload: Mapping[str, Any]


def _log_dir(base_dir: str = "/root/xtalk-dev/log") -> Path:
    now = datetime.now()
    p = Path(base_dir) / f"{now.year:04d}" / f"{now.month:02d}" / f"{now.day:02d}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def append_llm_request_context(
    *,
    provider: str,
    model: str,
    mode: str,
    payload: Mapping[str, Any],
    base_dir: str = "/root/xtalk-dev/log",
    log_filename: str = "log.txt",
) -> None:
    """
    Append an "LLM Request Context" section to the daily log file.
    """
    item = LLMRequestLogItem(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        provider=str(provider),
        model=str(model),
        mode=str(mode),
        payload=payload,
    )

    section_lines: list[str] = []
    section_lines.append("=" * 80)
    section_lines.append(f"LLM Request Context - {item.timestamp}")
    section_lines.append("=" * 80)
    section_lines.append(f"provider: {item.provider}")
    section_lines.append(f"model: {item.model}")
    section_lines.append(f"mode: {item.mode}")
    section_lines.append("")
    section_lines.append("payload (exact):")
    section_lines.append(
        json.dumps(item.payload, ensure_ascii=False, indent=2, sort_keys=False)
    )
    section_lines.append("")

    out = "\n".join(section_lines) + "\n"
    target = _log_dir(base_dir) / log_filename

    # Serialize writes across threads/tasks
    with _LOCK:
        with open(target, "a", encoding="utf-8") as f:
            f.write(out)
            f.flush()


def _safe_truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 20)] + f"...[truncated {len(text) - max_len} chars]"


def serialize_langchain_messages(
    messages: Sequence["BaseMessage"],
    *,
    max_content_chars: int = 20_000,
) -> list[dict[str, Any]]:
    """
    Convert LangChain messages into a JSON-serializable list.

    This is used for OpenAI-compatible logging where the "exact payload" at the
    HTTP layer is hidden behind SDK/LangChain, but the messages we pass to
    ChatOpenAI are the ground truth context.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = "unknown"
        if isinstance(m, SystemMessage):
            role = "system"
        elif isinstance(m, HumanMessage):
            role = "user"
        elif isinstance(m, AIMessage):
            role = "assistant"
        elif isinstance(m, ToolMessage):
            role = "tool"

        content = getattr(m, "content", "")
        if isinstance(content, (bytes, bytearray)):
            content_ser: Any = f"<bytes length={len(content)}>"
        elif isinstance(content, list):
            # Keep multimodal blocks as-is but redact any bytes
            blocks: list[Any] = []
            for b in content:
                if isinstance(b, (bytes, bytearray)):
                    blocks.append(f"<bytes length={len(b)}>")
                else:
                    blocks.append(b)
            content_ser = blocks
        else:
            content_ser = _safe_truncate(str(content), max_content_chars)

        item: dict[str, Any] = {"role": role, "content": content_ser}

        # Include tool call metadata if present (best-effort)
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            item["tool_calls"] = tool_calls

        tool_call_id = getattr(m, "tool_call_id", None)
        if tool_call_id:
            item["tool_call_id"] = tool_call_id

        name = getattr(m, "name", None)
        if name:
            item["name"] = name

        out.append(item)

    return out

