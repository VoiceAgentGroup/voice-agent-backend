"""
Simple test script demonstrating Bedrock Claude ChatModel usage.

This script shows how to use BedrockClaudeChatModel directly,
similar to the reference code provided.
"""

from src.xtalk.llm.bedrock_claude import BedrockClaudeChatModel
from langchain_core.messages import HumanMessage, SystemMessage


def test_bedrock_claude():
    """Test Bedrock Claude model with a simple prompt."""
    # Initialize the model
    model = BedrockClaudeChatModel(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        region_name="us-east-1",
        max_tokens=512,
        temperature=0.5,
    )

    # Define the prompt
    prompt = "Describe the purpose of a 'hello world' program in one line."

    # Create messages
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=prompt),
    ]

    print("Testing non-streaming generation:")
    print(f"Prompt: {prompt}\n")

    # Test non-streaming generation
    response = model.invoke(messages)
    print(f"Response: {response.content}\n")

    print("Testing streaming generation:")
    print(f"Prompt: {prompt}\n")
    print("Response (streaming): ", end="", flush=True)

    # Test streaming generation
    for chunk in model.stream(messages):
        print(chunk.content, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    test_bedrock_claude()
