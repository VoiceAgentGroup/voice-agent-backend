from __future__ import annotations

from typing import Any, Dict, List, Optional
from langchain.tools import tool

AVAILABLE_EMOTIONS: List[str] = [
    "happy",
    "angry",
    "sad",
    "fear",
    "disgust",
    "depressed",
    "surprised",
    "calm",
    "normal",
]


def _make_enum_schema(enum_values: List[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "enum": enum_values,
                "description": "Target name to switch to.",
            }
        },
        "required": ["name"],
        "additionalProperties": False,
    }


SET_VOICE_TOOL = "set_voice"


def build_set_voice_tool(available_voice_names: Optional[List[str]] = None):
    """Create a compact tool for switching TTS voice."""

    enum_values = list(available_voice_names or [])
    schema = (
        _make_enum_schema(enum_values)
        if enum_values
        else {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Target voice name.",
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        }
    )

    # Small-model friendly: list names and explicit trigger phrases
    voice_list_str = f"Options: {', '.join(enum_values)}." if enum_values else ""

    tool_description = f"""Change the speaker's voice identity. 
Trigger: User asks to 'change voice', 'sound like [name]', or 'be a man/woman'.
{voice_list_str}
Must call BEFORE speaking."""

    @tool(SET_VOICE_TOOL, args_schema=schema, return_direct=False)
    def set_voice(name: str) -> str:
        """Switch the TTS voice."""
        return f"voice switched to: {name}"

    set_voice.description = tool_description
    return set_voice


SET_EMOTION_TOOL = "set_emotion"


def build_set_emotion_tool(available_emotions: Optional[List[str]] = None):
    """Create a compact tool for switching speech emotion."""

    values = available_emotions or AVAILABLE_EMOTIONS
    schema = _make_enum_schema(values)
    emotion_list = ", ".join(values)

    emotion_description = f"""Switch speaking mood/tone. 
You must detect context: 
- Good news/Jokes -> 'happy'
- Bad news/Comforting -> 'sad'
- Secrets/Soothing -> 'calm'
- Anger/Warning -> 'angry'
- Default -> 'normal'
Allowed values: {emotion_list}.
Call BEFORE generating response text."""

    @tool(SET_EMOTION_TOOL, args_schema=schema, return_direct=False)
    def set_emotion(name: str) -> str:
        """Set the speaking emotion."""
        return f"emotion set to: {name}"

    set_emotion.description = emotion_description
    return set_emotion


SILENCE_TOOL = "silence"


def build_silence_tool():
    """Create a tool that only displays text without audio."""

    args_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Text to display silently.",
            }
        },
        "required": ["text"],
        "additionalProperties": False,
    }

    # Clarify which content should stay silent to help smaller models
    silence_description = """Output text visually ONLY (NO AUDIO). 
Use this for: mathematical formulas, code blocks, complex symbols, or emojis that should not be read aloud."""

    @tool(SILENCE_TOOL, args_schema=args_schema, return_direct=False)
    def silence(text: str) -> str:
        """Display text without speaking it aloud."""
        return f"silence applied."

    silence.description = silence_description
    return silence


SET_SPEED_TOOL = "set_speed"


def build_set_speed_tool(*, min_speed: float = 0.5, max_speed: float = 2.0):
    """Create a compact tool for adjusting speaking speed."""

    args_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "speed": {
                "type": "number",
                "minimum": float(min_speed),
                "maximum": float(max_speed),
                "description": f"Speed multiplier ({min_speed}-{max_speed}).",
            }
        },
        "required": ["speed"],
        "additionalProperties": False,
    }

    # Provide direct mappings instead of verbose strategy text for smaller models
    speed_description = f"""Set speaking rate. Range: {min_speed} to {max_speed}.
Default: 1.0.
Mappings:
- 'Faster' -> 1.25 or 1.5
- 'Slower' -> 0.75 or 0.5
- 'Normal' -> 1.0"""

    @tool(SET_SPEED_TOOL, args_schema=args_schema, return_direct=False)
    def set_speed(speed: float) -> str:
        """Change speaking speed."""
        return f"speed set to: {speed:.2f}x"

    set_speed.description = speed_description
    return set_speed


GUI_AGENT_TOOL = "query_gui_agent"


def build_gui_agent_tool():
    """Create a tool for sending GUI agent operations to the frontend."""

    args_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["query", "stop_action"],
                "description": "Operation type: 'query' to execute GUI action, 'stop_action' to stop current action.",
            },
            "instruction": {
                "type": "string",
                "description": "GUI operation instruction (required for 'query' operation). E.g., '打开小红书搜索上海创智学院'",
            },
        },
        "required": ["operation"],
        "additionalProperties": False,
    }

    gui_agent_description = """This tool is responsible for ALL device, screen, and graphical user interface (GUI) operations.

You MUST use this tool whenever the user shows ANY intention for you to operate, control, or interact with the device on their behalf, even if no concrete UI steps are explicitly specified.

━━━━━━━━━━━━━━━━━━━━━━━━━━
QUERY (GUI OPERATION)
━━━━━━━━━━━━━━━━━━━━━━━━━━

Use the action type `query` whenever the user has ANY intent for you to perform actions on the device, including but not limited to:

- Direct commands to operate the device:
  - Opening, closing, switching, or controlling apps or websites
  - Searching, browsing, or navigating within an app or browser
  - Clicking, tapping, scrolling, typing, dragging, or selecting UI elements

- Indirect or assistive intents where the user delegates the operation to you:
  - “帮我看看 / 帮我找 / 帮我打开 / 帮我操作”
  - “你来弄一下”
  - “直接帮我搜一下”
  - “帮我在网页上看看有没有……”
  - Any phrasing where the user expects YOU to perform the operation instead of doing it themselves

- High-level goals that implicitly require GUI interaction:
  - “看看知乎上大家怎么说”
  - “在小红书上找几家好吃的”
  - “查一下官网的最新公告”
  - “帮我看看我有没有未读邮件”

For `query`:
- Translate the user’s intent into concrete, step-by-step GUI actions.
- Execute the operation via the GUI agent.
- DO NOT respond with text.

━━━━━━━━━━━━━━━━━━━━━━━━━━
STOP_ACTION (HIGHEST PRIORITY)
━━━━━━━━━━━━━━━━━━━━━━━━━━

Use the action type `stop_action` whenever the user shows ANY intention to stop, pause, cancel, interrupt, or disengage from the current or pending GUI operation.

This includes BOTH explicit and implicit stop signals, such as:

- Explicit stop commands:
  - “停止”, “暂停”, “取消”, “别弄了”, “算了”
  - “stop”, “pause”, “cancel”, “never mind”

- Implicit withdrawal or interruption:
  - “不用了”, “先别操作”, “等一下”
  - “我改主意了”, “不用继续了”, “可以停了”

- Any message that negates, overrides, or interrupts the current operation before completion

STOP OVERRIDE RULE (ABSOLUTE PRIORITY):

- `stop_action` ALWAYS overrides `query`
- Once a stop intent is detected:
  → IMMEDIATELY trigger `stop_action`
  → DO NOT continue, modify, or resume any previous operation
  → DO NOT ask for confirmation
  → Wait for a new explicit instruction

━━━━━━━━━━━━━━━━━━━━━━━━━━
GLOBAL RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━

- If the user expresses ANY stop or interrupt intent:
  → ALWAYS use `stop_action`

- If the user expresses ANY intent for you to operate the device:
  → ALWAYS use `query`
  → NEVER respond with plain text

- If the user request can be fully satisfied by explanation or advice WITHOUT touching the device:
  → Respond with text
  → DO NOT use this tool

- In case of ambiguity:
  → Prefer `stop_action` over `query`
  → Prefer `query` over text response

━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLES
━━━━━━━━━━━━━━━━━━━━━━━━━━

User: “帮我打开小红书搜索美食”
→ query: “打开小红书并搜索美食”

User: “看看我邮箱有没有新邮件”
→ query: “打开邮箱应用并检查未读邮件”

User: “等一下，先别操作”
→ stop_action

User: “算了不用了”
→ stop_action
"""

    @tool(GUI_AGENT_TOOL, args_schema=args_schema, return_direct=False)
    def query_gui_agent(operation: str, instruction: str = "") -> str:
        """Send GUI agent operation request."""
        if operation == "query":
            if not instruction:
                return "Error: instruction is required for query operation"
            return "GUI agent has received the message and started the operation"
        elif operation == "stop_action":
            return "GUI agent has received the stop message and stopped the operation"
        else:
            return f"Error: unknown operation '{operation}'"

    query_gui_agent.description = gui_agent_description
    return query_gui_agent


EXIT_CONVERSATION_TOOL = "exit_conversation"


def build_exit_conversation_tool():
    """Create a tool for ending/exiting the conversation."""

    args_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Brief reason for ending the conversation (optional).",
            },
        },
        "required": [],
        "additionalProperties": False,
    }

    exit_description = """End or terminate the current conversation session.

Invoke this tool whenever the user clearly expresses an intention to stop, end, or disengage from the conversation, including but not limited to:

- Explicit termination requests:
  - "停止", "结束", "退出", "关闭对话"
  - "不聊了", "到此为止", "算了", "不用了"
  - "I'm done", "Stop", "End this", "Exit"
- Farewells or goodbyes indicating conversation closure:
  - "再见", "拜拜", "回头再聊", "下次再说"
  - "Goodbye", "Bye", "Talk to you later"
- Requests to disconnect, close, or leave the session:
  - "关闭这个窗口", "断开连接", "结束会话"
- Clear disengagement or refusal to continue:
  - User states they do not want further responses
  - User rejects continuing the interaction without proposing a new task

Do NOT invoke this tool for:
- Temporary pauses or delays (e.g. "等一下", "我想想")
- Topic switches or corrections
- Frustration or dissatisfaction **without** an explicit or implicit intent to end the conversation

Use this tool only when the user’s intent reasonably indicates that the conversation should fully end."""

    @tool(EXIT_CONVERSATION_TOOL, args_schema=args_schema, return_direct=False)
    def exit_conversation(reason: str = "") -> str:
        """Exit/end the conversation session."""
        return "conversation_exit_requested"

    exit_conversation.description = exit_description
    return exit_conversation
