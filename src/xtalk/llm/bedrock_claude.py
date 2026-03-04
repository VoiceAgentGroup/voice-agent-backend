import json
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import boto3
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    ToolCall,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.messages import ToolCallChunk
from langchain_core.tools import BaseTool

from .request_context_logger import append_llm_request_context


class BedrockClaudeChatModel(BaseChatModel):
    """LangChain adapter for AWS Bedrock Claude models using native inference API."""

    model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"
    region_name: str = "us-east-1"
    max_tokens: int = 512
    temperature: float = 0.5
    anthropic_version: str = "bedrock-2023-05-31"

    _client: Any = None
    bound_tools: Optional[List[Dict[str, Any]]] = None

    def __init__(
        self,
        model_id: str = "anthropic.claude-3-haiku-20240307-v1:0",
        region_name: str = "us-east-1",
        max_tokens: int = 512,
        temperature: float = 0.5,
        anthropic_version: str = "bedrock-2023-05-31",
        bound_tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.region_name = region_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.anthropic_version = anthropic_version
        self.bound_tools = bound_tools

        # Initialize Bedrock Runtime client with config for better error handling
        try:
            import botocore.config
            # Configure client with longer timeouts and retry settings
            config = botocore.config.Config(
                connect_timeout=60,
                read_timeout=300,
                retries={
                    'max_attempts': 3,
                    'mode': 'adaptive'
                }
            )
            self._client = boto3.client("bedrock-runtime", region_name=region_name, config=config)
        except Exception as e:
            print(f"ERROR: Failed to initialize Bedrock client: {e}", flush=True)
            raise

    def _convert_messages_to_anthropic_format(
        self, messages: List[BaseMessage]
    ) -> List[Dict[str, Any]]:
        """Convert LangChain message objects into Anthropic's native message format."""
        anthropic_messages = []
        system_content = None
        # Track tool use IDs from the last assistant message
        last_tool_use_ids = set()

        for i, message in enumerate(messages):
            if isinstance(message, SystemMessage):
                # Anthropic API expects system message as a separate field
                system_content = message.content
            elif isinstance(message, HumanMessage):
                # Convert to Anthropic format: {"role": "user", "content": [...]}
                content = message.content
                if isinstance(content, str):
                    anthropic_messages.append(
                        {"role": "user", "content": [{"type": "text", "text": content}]}
                    )
                elif isinstance(content, list):
                    # Handle multi-modal content if needed
                    anthropic_messages.append({"role": "user", "content": content})
                else:
                    anthropic_messages.append(
                        {"role": "user", "content": [{"type": "text", "text": str(content)}]}
                    )
                # Reset tool use tracking after user message
                last_tool_use_ids = set()
            elif isinstance(message, AIMessage):
                # Convert assistant message, including tool calls
                content = message.content
                anthropic_content = []
                # Track tool use IDs for this assistant message
                current_msg_tool_use_ids = set()
                
                # Add text content
                if content:
                    if isinstance(content, str):
                        anthropic_content.append({"type": "text", "text": content})
                    else:
                        anthropic_content.append({"type": "text", "text": str(content)})
                
                # Add tool use blocks if present
                tool_calls = getattr(message, "tool_calls", None) or []
                print(f"DEBUG: Processing AIMessage with {len(tool_calls)} tool_calls", flush=True)
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict):
                        tool_name = tool_call.get("name", "")
                        tool_args = tool_call.get("args", {})
                        tool_id = tool_call.get("id", "")
                    else:
                        tool_name = getattr(tool_call, "name", "")
                        tool_args = getattr(tool_call, "args", {})
                        tool_id = getattr(tool_call, "id", "")
                    
                    if tool_name:
                        # Ensure we have a valid tool ID
                        if not tool_id:
                            tool_id = f"toolu_{len(anthropic_content)}"
                        print(f"DEBUG: Adding tool_use: name={tool_name}, id={tool_id}, args={tool_args}", flush=True)
                        current_msg_tool_use_ids.add(tool_id)
                        last_tool_use_ids.add(tool_id)
                        # Ensure tool_args is a dict
                        if not isinstance(tool_args, dict):
                            if isinstance(tool_args, str):
                                try:
                                    tool_args = json.loads(tool_args)
                                except (json.JSONDecodeError, TypeError):
                                    tool_args = {}
                            else:
                                tool_args = {}
                        anthropic_content.append({
                            "type": "tool_use",
                            "id": tool_id,
                            "name": tool_name,
                            "input": tool_args,
                        })
                
                if anthropic_content:
                    anthropic_messages.append(
                        {
                            "role": "assistant",
                            "content": anthropic_content,
                        }
                    )
                    # Update last_tool_use_ids with IDs from this message
                    last_tool_use_ids.update(current_msg_tool_use_ids)
            elif isinstance(message, ToolMessage):
                # Convert ToolMessage to Anthropic format
                # ToolMessage should be merged with the previous user message or create a new one
                tool_call_id = getattr(message, "tool_call_id", "")
                content = message.content
                print(f"DEBUG: Processing ToolMessage with tool_call_id={tool_call_id}", flush=True)
                
                # Always search backwards through assistant messages to find matching tool_use
                # Don't rely on last_tool_use_ids as it may be reset by user messages
                found = False
                all_tool_use_ids = []
                if anthropic_messages:
                    for msg in reversed(anthropic_messages):
                        if msg.get("role") == "assistant":
                            msg_content = msg.get("content", [])
                            for block in msg_content:
                                if block.get("type") == "tool_use":
                                    block_id = block.get("id", "")
                                    all_tool_use_ids.append(block_id)
                                    if block_id == tool_call_id:
                                        found = True
                                        # Update tracking for future reference
                                        last_tool_use_ids.add(tool_call_id)
                                        break
                            if found:
                                break
                
                if not found:
                    # Skip this ToolMessage if the corresponding tool_use doesn't exist
                    print(
                        f"WARNING: Skipping ToolMessage with tool_call_id {tool_call_id} - no corresponding tool_use found. "
                        f"Searching through {len(anthropic_messages)} messages. "
                        f"Found tool_use IDs in messages: {all_tool_use_ids}",
                        flush=True
                    )
                    continue
                
                # Check if the last message is a user message - if so, append to it
                if anthropic_messages and anthropic_messages[-1].get("role") == "user":
                    # Append tool_result to the last user message
                    anthropic_messages[-1]["content"].append({
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": str(content) if content else "",
                    })
                else:
                    # Create a new user message with tool_result
                    anthropic_messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_call_id,
                                "content": str(content) if content else "",
                            }
                        ],
                    })
            else:
                # Treat other message types as user messages
                content = str(message.content) if hasattr(message, "content") else str(message)
                anthropic_messages.append(
                    {"role": "user", "content": [{"type": "text", "text": content}]}
                )
                # Reset tool use tracking after user message
                last_tool_use_ids = set()

        return anthropic_messages, system_content

    def _convert_tools_to_anthropic_format(
        self, tools: Sequence[BaseTool]
    ) -> List[Dict[str, Any]]:
        """Convert LangChain tools to Anthropic tool format."""
        anthropic_tools = []
        for tool in tools:
            # Get tool schema
            args_schema = {}
            if hasattr(tool, "args_schema") and tool.args_schema:
                print(f"DEBUG: Converting tool {tool.name}, args_schema type: {type(tool.args_schema)}, value: {tool.args_schema}", flush=True)
                # Try to get JSON schema from Pydantic model
                try:
                    if hasattr(tool.args_schema, "model_json_schema"):
                        args_schema = tool.args_schema.model_json_schema()
                        print(f"DEBUG: Using model_json_schema for {tool.name}: {args_schema}", flush=True)
                    elif hasattr(tool.args_schema, "schema"):
                        args_schema = tool.args_schema.schema()
                        print(f"DEBUG: Using schema() for {tool.name}: {args_schema}", flush=True)
                    elif isinstance(tool.args_schema, dict):
                        # If args_schema is already a dict, use it directly
                        args_schema = tool.args_schema
                        print(f"DEBUG: Using dict args_schema for {tool.name}: {args_schema}", flush=True)
                    else:
                        # Fallback: build basic schema from tool args
                        args_schema = {"type": "object", "properties": {}}
                        print(f"WARNING: Using fallback schema for {tool.name}", flush=True)
                except Exception as e:
                    print(f"WARNING: Failed to get schema for tool {tool.name}: {e}", flush=True)
                    args_schema = {"type": "object", "properties": {}}
            else:
                # No schema available, create empty schema
                print(f"WARNING: No args_schema for tool {tool.name}", flush=True)
                args_schema = {"type": "object", "properties": {}}
            
            # Build Anthropic tool format
            anthropic_tool = {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": args_schema,
            }
            print(f"DEBUG: Final Anthropic tool format for {tool.name}: {json.dumps(anthropic_tool, indent=2)}", flush=True)
            anthropic_tools.append(anthropic_tool)
        return anthropic_tools

    def bind_tools(
        self,
        tools: Sequence[Union[BaseTool, dict]],
        **kwargs: Any,
    ) -> "BedrockClaudeChatModel":
        """Bind tools to the model for tool use."""
        # Convert tools to Anthropic format
        if self.bound_tools is None:
            # Convert LangChain tools to Anthropic format
            tool_list = list(tools)
            anthropic_tools = self._convert_tools_to_anthropic_format(tool_list)
        else:
            # Merge with existing tools
            tool_list = list(tools)
            existing_tools = self.bound_tools
            new_tools = self._convert_tools_to_anthropic_format(tool_list)
            # Merge tool lists (avoid duplicates by name)
            tool_names = {t["name"] for t in existing_tools}
            for tool in new_tools:
                if tool["name"] not in tool_names:
                    existing_tools.append(tool)
            anthropic_tools = existing_tools

        # Create a new instance with bound tools
        return BedrockClaudeChatModel(
            model_id=self.model_id,
            region_name=self.region_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            anthropic_version=self.anthropic_version,
            bound_tools=anthropic_tools,
        )

    def _build_request_body(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build the native request payload for Anthropic Claude."""
        request = {
            "anthropic_version": self.anthropic_version,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": messages,
        }

        if system:
            request["system"] = system

        if stop:
            request["stop_sequences"] = stop

        # Add tools if bound
        if self.bound_tools:
            request["tools"] = self.bound_tools

        return request

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate a non-streaming response."""
        # Convert messages to Anthropic format
        anthropic_messages, system_content = self._convert_messages_to_anthropic_format(messages)

        # Build request
        request_body = self._build_request_body(
            anthropic_messages, system=system_content, stop=stop
        )
        # Log exact payload sent to Bedrock API (system + messages + tools)
        try:
            append_llm_request_context(
                provider="bedrock_anthropic",
                model=self.model_id,
                mode="non_stream",
                payload=request_body,
            )
        except Exception:
            # Never break inference due to logging failures
            pass
        request_json = json.dumps(request_body)

        try:
            # Invoke model (non-streaming)
            response = self._client.invoke_model(modelId=self.model_id, body=request_json)
            response_body = json.loads(response["body"].read())

            # Extract content from response
            content_parts = response_body.get("content", [])
            text_content = ""
            tool_calls = []
            
            for part in content_parts:
                if part.get("type") == "text":
                    text_content += part.get("text", "")
                elif part.get("type") == "tool_use":
                    # Extract tool call information
                    tool_call = ToolCall(
                        name=part.get("name", ""),
                        args=part.get("input", {}),
                        id=part.get("id", ""),
                    )
                    tool_calls.append(tool_call)

            # Wrap output in ChatResult
            message = AIMessage(content=text_content, tool_calls=tool_calls if tool_calls else [])
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])

        except Exception as e:
            print(f"ERROR: Bedrock Claude generation failed: {e}", flush=True)
            raise

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream the response tokens."""
        # Convert messages to Anthropic format
        anthropic_messages, system_content = self._convert_messages_to_anthropic_format(messages)
        print(f"DEBUG: _stream called with {len(messages)} messages, converted to {len(anthropic_messages)} anthropic messages", flush=True)

        # Build request
        request_body = self._build_request_body(
            anthropic_messages, system=system_content, stop=stop
        )
        # Log exact payload sent to Bedrock API (system + messages + tools)
        try:
            append_llm_request_context(
                provider="bedrock_anthropic",
                model=self.model_id,
                mode="stream",
                payload=request_body,
            )
        except Exception:
            # Never break inference due to logging failures
            pass
        request_json = json.dumps(request_body)
        print(f"DEBUG: Request body keys: {list(request_body.keys())}, has tools: {'tools' in request_body}", flush=True)

        try:
            # Invoke model with streaming
            print(f"DEBUG: Invoking model {self.model_id} with streaming...", flush=True)
            try:
                streaming_response = self._client.invoke_model_with_response_stream(
                    modelId=self.model_id, body=request_json
                )
                print(f"DEBUG: Streaming response received, starting to process events...", flush=True)
            except Exception as stream_error:
                # Provide more detailed error information
                error_msg = str(stream_error)
                error_type = type(stream_error).__name__
                print(f"ERROR: Failed to invoke Bedrock model with streaming: {error_type}: {error_msg}", flush=True)
                print(f"ERROR: Model ID: {self.model_id}, Region: {self.region_name}", flush=True)
                print(f"ERROR: Request body size: {len(request_json)} bytes", flush=True)
                # Re-raise with more context
                raise Exception(f"Bedrock streaming invocation failed ({error_type}): {error_msg}") from stream_error

            # Extract and yield response text in real-time
            has_yielded = False
            current_tool_use = None
            all_tool_calls = []  # Collect all tool calls
            
            for event in streaming_response["body"]:
                chunk_data = json.loads(event["chunk"]["bytes"])
                chunk_type = chunk_data.get("type")
                
                # Debug: print all chunk types
                if chunk_type not in ["message_delta", "message_stop"]:
                    print(f"DEBUG: Received chunk type: {chunk_type}, data keys: {list(chunk_data.keys())}", flush=True)

                if chunk_type == "content_block_delta":
                    # Extract text delta or tool use delta
                    delta = chunk_data.get("delta", {})
                    print(f"DEBUG: content_block_delta, delta keys: {list(delta.keys())}, delta={delta}", flush=True)
                    if "text" in delta:
                        text = delta.get("text", "")
                        if text:
                            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
                            has_yielded = True
                    elif delta.get("type") == "input_json_delta":
                        # Tool use input delta (incremental JSON updates)
                        # The partial_json field in delta contains the incremental JSON string
                        tool_input_delta = delta.get("partial_json", "")
                        print(f"DEBUG: Tool use input_json_delta received, partial_json='{tool_input_delta}', current_tool_use={current_tool_use}", flush=True)
                        if current_tool_use:
                            # Accumulate tool input as string (will parse later)
                            if "input" not in current_tool_use:
                                current_tool_use["input"] = ""
                            if tool_input_delta:
                                current_tool_use["input"] += tool_input_delta
                                print(
                                    f"DEBUG: Accumulating tool input for {current_tool_use.get('name', 'unknown')}: "
                                    f"partial_json='{tool_input_delta}', accumulated='{current_tool_use['input']}'",
                                    flush=True
                                )
                            else:
                                print(f"DEBUG: Tool use delta has empty partial_json", flush=True)
                        else:
                            print(f"DEBUG: Tool use input_json_delta received but no current_tool_use", flush=True)
                elif chunk_type == "content_block_start":
                    # Content block started (can be used for metadata)
                    block = chunk_data.get("content_block", {})
                    if block.get("type") == "tool_use":
                        # Initialize tool use block - input may be empty or contain initial value
                        # Note: input in content_block_start might be a dict or string
                        initial_input = block.get("input", "")
                        print(f"DEBUG: content_block_start for tool_use, block keys: {list(block.keys())}, input type: {type(initial_input)}, input value: {repr(initial_input)}", flush=True)
                        
                        # Handle initial input - if it's an empty dict, start with empty string
                        # The actual input will come from partial_json deltas
                        if isinstance(initial_input, dict):
                            # If input is a dict, check if it's empty
                            if not initial_input:
                                # Empty dict means input will come from deltas, start with empty string
                                initial_input = ""
                            else:
                                # Non-empty dict, convert to JSON string
                                initial_input = json.dumps(initial_input)
                        elif not isinstance(initial_input, str):
                            initial_input = str(initial_input) if initial_input else ""
                        
                        current_tool_use = {
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "input": initial_input,
                        }
                        print(
                            f"DEBUG: Tool use block started: name={current_tool_use['name']}, "
                            f"id={current_tool_use['id']}, initial_input={repr(initial_input)}, "
                            f"initial_input_type={type(initial_input)}",
                            flush=True
                        )
                        # Yield empty content if this is the first block and no text has been yielded
                        if not has_yielded:
                            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
                            has_yielded = True
                    elif block.get("type") == "text":
                        # Text block started - ensure we yield at least empty content if nothing else
                        if not has_yielded:
                            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
                            has_yielded = True
                elif chunk_type == "content_block_stop":
                    # Content block finished
                    if current_tool_use:
                        # Tool use completed - create ToolCall and add to list
                        tool_input = current_tool_use.get("input", "")
                        tool_name = current_tool_use.get("name", "")
                        
                        # Log the raw input for debugging
                        print(
                            f"DEBUG: Processing tool call stop for {tool_name}, raw input: {repr(tool_input)}",
                            flush=True
                        )
                        
                        # Parse input if it's a string (JSON)
                        if isinstance(tool_input, str):
                            tool_input_str = tool_input.strip()
                            if tool_input_str:
                                try:
                                    tool_input = json.loads(tool_input_str)
                                    print(
                                        f"DEBUG: Parsed tool input for {tool_name}: {tool_input}",
                                        flush=True
                                    )
                                except (json.JSONDecodeError, TypeError) as e:
                                    # If parsing fails, treat as empty dict
                                    print(
                                        f"WARNING: Failed to parse tool input for {tool_name}: {repr(tool_input_str)}. Error: {e}",
                                        flush=True
                                    )
                                    tool_input = {}
                            else:
                                # Empty string means no input provided
                                print(
                                    f"WARNING: Empty tool input for {tool_name} - this may cause tool invocation to fail",
                                    flush=True
                                )
                                tool_input = {}
                        elif not isinstance(tool_input, dict):
                            print(
                                f"WARNING: Tool input for {tool_name} is not a string or dict: {type(tool_input)}",
                                flush=True
                            )
                            tool_input = {}
                        
                        tool_call = ToolCall(
                            name=tool_name,
                            args=tool_input,
                            id=current_tool_use.get("id", ""),
                        )
                        all_tool_calls.append(tool_call)
                        print(
                            f"INFO: Created tool call: name={tool_name}, args={tool_input}, id={tool_call['id']}",
                            flush=True
                        )
                        # Yield a chunk with tool call information
                        # ToolCallChunk expects args as JSON string, not dict
                        args_json = json.dumps(tool_call["args"]) if tool_call["args"] else "{}"
                        tool_call_chunk = ToolCallChunk(
                            name=tool_call["name"],
                            args=args_json,
                            id=tool_call["id"],
                            index=len(all_tool_calls) - 1,
                        )
                        yield ChatGenerationChunk(
                            message=AIMessageChunk(content="", tool_call_chunks=[tool_call_chunk]),
                            tool_call_chunks=[tool_call_chunk],
                        )
                        has_yielded = True
                        current_tool_use = None
                elif chunk_type == "message_delta":
                    # Message-level delta (stop reason, etc.)
                    pass
                elif chunk_type == "message_stop":
                    # Message finished - yield final chunk with all tool calls if any
                    if all_tool_calls and not has_yielded:
                        # If we only have tool calls and no text, yield them
                        tool_call_chunks = [
                            ToolCallChunk(
                                name=tc["name"],
                                args=json.dumps(tc["args"]) if tc["args"] else "{}",
                                id=tc["id"],
                                index=i,
                            )
                            for i, tc in enumerate(all_tool_calls)
                        ]
                        yield ChatGenerationChunk(
                            message=AIMessageChunk(content="", tool_call_chunks=tool_call_chunks),
                            tool_call_chunks=tool_call_chunks,
                        )
                        has_yielded = True
                    break
            
            # Ensure we yield at least one chunk if nothing was yielded
            if not has_yielded:
                # If we have tool calls, include them
                if all_tool_calls:
                    tool_call_chunks = [
                        ToolCallChunk(
                            name=tc["name"],
                            args=json.dumps(tc["args"]) if tc["args"] else "{}",
                            id=tc["id"],
                            index=i,
                        )
                        for i, tc in enumerate(all_tool_calls)
                    ]
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(content="", tool_call_chunks=tool_call_chunks),
                        tool_call_chunks=tool_call_chunks,
                    )
                else:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=""))

        except Exception as e:
            print(f"ERROR: Bedrock Claude streaming failed: {e}", flush=True)
            raise

    @property
    def _llm_type(self) -> str:
        return "bedrock_claude"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "region_name": self.region_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "anthropic_version": self.anthropic_version,
        }
