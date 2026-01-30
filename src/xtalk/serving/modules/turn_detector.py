# -*- coding: utf-8 -*-
"""
Turn-taking detection using LLM classification.

Classifies ASR transcripts into semantic tags:
- <complete>: User finished speaking, system should respond
- <incomplete>: User is mid-sentence, still speaking
- <backchannel>: Non-substantive utterance (uh-huh, hmm, 嗯)
- <wait>: User paused but may continue- <ignore>: User is talking to someone else or ASR result is unclear"""

from typing import Any
from typing import Iterable
from ..events import BaseEvent
import requests

# Default configuration
DEFAULT_API_URL = "http://localhost:30002/v1/chat/completions"
DEFAULT_MODEL = "qwen3-1.7b"


TURN_DETECTION_PROMPT_v1 = """You are a dialogue turn-taking classifier.

Task:
Given ONE ASR transcript utterance from the human user, classify it with a semantic tag.

Semantic Tags and Rules:
- <complete> = User finished speaking AND is addressing the AI assistant (question, command, or statement expecting response).
- <incomplete> = User is mid-sentence or the utterance is cut off and will likely continue speaking. This will cause the system to wait for more input indefinitely.
- <wait> = User stopped but context suggests they may continue speaking (but doesn't have to). This will cause the system to wait briefly for more input, but will continue after timeout if no more input arrives.
- <ignore> = The ASR transcript is not a question or command (not something the assistant should respond to).

Output format:
Return ONLY the semantic tag, nothing else.

Examples:
1) If the utterance is a question or command to the assistant => <complete>
2) If the utterance ends abruptly mid-word or mid-phrase => <incomplete>
4) If the utterance is not something the assistant could/should respond to => <ignore>
5) If the utterance is complete but could be a pause before continuing => <wait>
6) If unclear, garbled, nonsensical, or too short to determine intent => <ignore>
7) If the utterance sounds like background conversation not directed at the assistant => <ignore>

Input: "今天天气怎么样"
Output: <complete>

Input: "帮我打开浏览器"
Output: <complete>

Input: "好的好的"
Output: <ignore>

Input: "往下滑"
Output: <complete>

Input: "返回"
Output: <complete>

Input: "我觉得这个还可以"
Output: <wait>

Input: "跟妈妈说我晚点回去"
Output: <ignore>

Input: "我想让你"
Output: <incomplete>

Input: "我想让你，打开小红书"
Output: <complete>

Input: "啊对对对他那个"
Output: <ignore>

Input: "针对这个，他说那个"
Output: <ignore>
"""

TURN_DETECTION_PROMPT_v2 = """
You are a dialogue turn-taking and speaker-attribution classifier for a voice assistant.

The ASR transcript may contain speaker tags like:
[S1], [S2], [S3], etc.

Each utterance may contain one or multiple speakers.
Your job is to determine:

1) Which speaker (if any) is primarily addressing the AI assistant.
2) Whether that speaker has finished their turn.

---

Definitions:

A "main speaker" is:
The speaker who is intentionally addressing the AI assistant
(e.g. asking a question, giving a command, or making a statement expecting the assistant to respond).
** USING CAPITAL LETTERS FOR SPEAKER TAGS **

If no one is addressing the assistant, main speaker = null.

---

Semantic Tags:

<complete>  = The main speaker finished speaking and expects a response from the assistant.
<incomplete> = The main speaker is mid-sentence or cut off and will continue speaking.
<wait> = The main speaker stopped speaking, but sounds like they might continue (pause, thinking, trailing off).
<ignore> = No speaker is addressing the assistant.

---

Rules:

- Only the main speaker can be <complete>, <incomplete>, or <wait>.
- If nobody is talking to the assistant, return <ignore> and main speaker = null.
- Background conversation between humans must be <ignore>.
- If multiple speakers appear, pick the one who is actually talking to the assistant.
- If the utterance is unclear, garbled, or too short to determine intent, return <ignore>.

---

Output format (STRICT):
Return a single line in this exact format:

<semantic_tag> | <speaker>

Where:
- <speaker> is S1, S2, S3, etc. if someone is talking to the assistant
- or "null" if no one is talking to the assistant

Do NOT output anything else.

---

Examples:

Input: "[S1] 你给我查询一下上海的天气吧，[S1]我说，[S1]就是。[S1]呃，[S1]我需要你查一下上海的天气"
Output: <complete> | S1

Input: "[S2] 帮我打开浏览器"
Output: <complete> | S2

Input: "[S1] 好的好的"
Output: <ignore> | null

Input: "[S1] 我觉得这个还可以"
Output: <wait> | S1

Input: "[S1] 我想让你"
Output: <incomplete> | S1

Input: "[S1] 我想让你，[S2] 打开小红书"
Output: <complete> | S2

Input: "[S1] 跟妈妈说我晚点回去"
Output: <ignore> | null

Input: "[S1] 啊对对对他那个"
Output: <ignore> | null

Input: "[S1] 这个，[S2] 你觉得怎么样"
Output: <complete> | S2

Input: "[S1] 针对这个，他说那个"
Output: <ignore> | null
"""

TURN_DETECTION_PROMPT_v3 = """You are a dialogue turn-taking classifier for a voice assistant.

Your job is to decide whether the assistant should respond NOW or wait.

You will be given:
1) Full conversation history between the user and the assistant.
2) The latest ASR transcript from the user.

You must classify ONLY the latest ASR transcript.

━━━━━━━━━━━━━━━━━━━━━━
Conversation history:
User: \{user_prompt1\}
Assistant: \{response1\}
User: \{user_prompt2\}
Assistant: \{response2\}

Latest ASR transcript:
\{text\}
━━━━━━━━━━━━━━━━━━━━━━

Your task:
Return exactly ONE semantic tag from the list below.

━━━━━━━━━━━━━━━━━━━━━━
Semantic Tags:

<complete>
= The user has finished speaking AND the assistant should respond now.

This includes:
- Direct questions
- Explicit commands
- Clear requests
- Statements that obviously expect an assistant reply
- Follow-ups that complete or continue a previous assistant turn

Examples:
- “今天天气怎么样”
- “帮我打开浏览器”
- “那你觉得哪个更好？”
- “继续说刚才那个”
- “不是，我是想问你这个怎么用”

━━━━━━━━━━━━━━━━━━━━━━
<incomplete>
= The user is clearly mid-sentence and will continue speaking.

Use this tag ONLY when the utterance is grammatically or semantically unfinished.

Strong indicators:
- Sentence cut off
- Ends with conjunctions or verb prefixes
- “我想…”
- “就是那个…”
- “然后你帮我…”
- “如果可以的话…”

Examples:
- “我想让你”
- “这个东西如果”
- “等下你帮我把”

IMPORTANT:
If the sentence feels syntactically unfinished → choose <incomplete>.

━━━━━━━━━━━━━━━━━━━━━━
<wait>
= The utterance is complete by itself, BUT context strongly suggests
the user may continue speaking.

Typical cases:
- Thinking aloud
- Evaluating something
- Partial opinions
- Response fragments
- Transitional phrases

Examples:
- “我觉得这个还可以”
- “好像有点问题”
- “嗯……让我想想”
- “这个怎么说呢”
- “对，是这个意思”

Rule:
If it COULD be the end, but ALSO very likely the user continues → <wait>.

━━━━━━━━━━━━━━━━━━━━━━
<ignore>
= The assistant should NOT respond.

This includes:
- Acknowledgements
- Backchannel speech
- Self-talk
- Filler sounds
- Talking to another human
- Messages not directed at the assistant
- Very short or unclear utterances
- semantically meaningless utterances

Examples:
- “好的好的”
- “嗯”
- “啊对对对”
- “他刚刚说的那个”
- “跟妈妈说我晚点回去”
- “不是不是不是”
- “爱呵呵呵呵呵呵”
- “哦哦哦哦哦”
━━━━━━━━━━━━━━━━━━━━━━
CRITICAL DECISION RULES:

1. Use conversation history.
   - If the user is replying to the assistant’s previous question,
     they are likely still speaking → prefer <wait>.
   - If the user is clearly finishing a response → <complete>.

2. Do NOT assume silence means completion.
   - Natural speech contains pauses.

3. Prefer:
   incomplete  > wait  > complete

   Only choose <complete> when you are confident the user wants
   the assistant to speak now.

4. If the utterance is ambiguous or meaningless or unclear:
   - If grammatically unfinished → <incomplete>
   - Else if sounds like thinking → <wait>
   - Else → <ignore>

━━━━━━━━━━━━━━━━━━━━━━
Output format:
Return ONLY one tag:

<complete>
<incomplete>
<wait>
<ignore>

Do NOT output explanations.
Do NOT output anything else.

"""



def detect_turn_taking(
    text: str,
    api_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
    history: Iterable[BaseEvent] | str | None = None,
) -> str:
    """
    Use LLM to classify the ASR transcript and return a semantic tag.
    
    Args:
        text: The ASR transcript to classify
        api_url: OpenAI-compatible API URL (default: localhost:30002)
        model: Model name to use
        api_key: API key for authentication (optional)
        extra_body: Extra parameters to include in request body
    
    Returns one of:
    - <complete>: User finished speaking, system should respond
    - <incomplete>: User is mid-sentence, still speaking
    - <backchannel>: Non-substantive utterance (uh-huh, hmm, 嗯)
    - <wait>: User paused but may continue
    - <ignore>: User is talking to someone else or ASR result is unclear
    """
    api_url = api_url or DEFAULT_API_URL
    model = model or DEFAULT_MODEL
    
    # If history is provided, format it into a readable conversation string
    history_text = ""
    if isinstance(history, str):
        history_text = history
    else:
        raise ValueError("History must be a string")

    user_content = (
        f"Conversation history:\n{history_text}\n\nLatest ASR transcript: {text}"
        if history_text
        else f"ASR transcript: {text}"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": TURN_DETECTION_PROMPT_v1},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    
    # Add extra body params if provided
    if extra_body:
        payload.update(extra_body)
    
    # Build headers
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.post(api_url, json=payload, headers=headers, timeout=5)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip().lower()
        print(f"[TurnDetector] Detecting text='{user_content}', Response='{content}'", flush=True)
        
        # Validate and normalize the semantic tag
        valid_tags = ["<complete>", "<incomplete>", "<backchannel>", "<wait>", "<ignore>"]
        talker_tags = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]
        main_talker = ""
        for talker in talker_tags:
            if talker in content:
                main_talker = talker
                break
        
        for tag in valid_tags:
            if tag in content:
                semantic_tag = tag
                break
        return semantic_tag, main_talker
        
        # Default to <wait> if unrecognized output
        print(f"[TurnDetector] Unrecognized response '{content}', defaulting to <wait>", flush=True)
        return "<wait>", ""
    except Exception as e:
        print(f"[TurnDetector] Error: {e}, defaulting to <complete>", flush=True)
        # On error, default to <complete> to avoid blocking responses
        return "<complete>", ""
