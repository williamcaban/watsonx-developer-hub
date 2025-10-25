"""Simple test client for the SQL RAG agent API."""
import os
import sys
import requests
import json
from typing import Optional

# API endpoint
API_URL = os.getenv("API_URL", "http://localhost:8000")


def chat_completion(messages: list[dict], stream: bool = False) -> Optional[dict]:
    """
    Send a chat completion request to the API.

    Args:
        messages: List of message dicts with 'role' and 'content'
        stream: Enable streaming

    Returns:
        Response dict or None if error
    """
    url = f"{API_URL}/v1/chat/completions"

    payload = {"messages": messages, "stream": stream}

    try:
        if stream:
            # Streaming request
            with requests.post(url, json=payload, stream=True) as response:
                response.raise_for_status()
                print("Assistant: ", end="", flush=True)

                for line in response.iter_lines():
                    if line:
                        line = line.decode("utf-8")
                        if line.startswith("data: "):
                            data_str = line[6:]  # Remove 'data: ' prefix

                            if data_str == "[DONE]":
                                print()  # New line at end
                                break

                            try:
                                data = json.loads(data_str)
                                if "choices" in data:
                                    delta = data["choices"][0].get("delta", {})
                                    content = delta.get("content", "")
                                    print(content, end="", flush=True)
                                elif "error" in data:
                                    print(f"\nError: {data['error']}")
                                    return None
                            except json.JSONDecodeError:
                                continue

                print()  # Final newline
                return {"status": "completed"}

        else:
            # Non-streaming request
            response = requests.post(url, json=payload)
            response.raise_for_status()
            result = response.json()

            if "choices" in result and len(result["choices"]) > 0:
                message = result["choices"][0]["message"]
                print(f"Assistant: {message['content']}")
                return result
            else:
                print("Error: Unexpected response format")
                return None

    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return None


def health_check() -> bool:
    """Check if the API is healthy."""
    try:
        response = requests.get(f"{API_URL}/health")
        response.raise_for_status()
        data = response.json()
        print(f"Health check: {data}")
        return data.get("status") == "healthy"
    except requests.exceptions.RequestException as e:
        print(f"Health check failed: {e}")
        return False


def interactive_chat():
    """Interactive chat session."""
    print("=" * 60)
    print("SQL RAG Agent - Interactive Chat")
    print("=" * 60)
    print("Type your questions about the database.")
    print("Commands: /stream (toggle streaming), /quit (exit)")
    print("=" * 60)
    print()

    # Check health
    if not health_check():
        print("\nWarning: API health check failed. Continuing anyway...")

    print()

    messages = []
    stream_mode = False

    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input == "/quit":
                print("Goodbye!")
                break
            elif user_input == "/stream":
                stream_mode = not stream_mode
                print(f"Streaming {'enabled' if stream_mode else 'disabled'}")
                continue
            elif user_input == "/clear":
                messages = []
                print("Conversation cleared")
                continue

            # Add user message
            messages.append({"role": "user", "content": user_input})

            # Get response
            result = chat_completion(messages, stream=stream_mode)

            if result and not stream_mode:
                # Add assistant response to history
                if "choices" in result:
                    assistant_message = result["choices"][0]["message"]["content"]
                    messages.append({"role": "assistant", "content": assistant_message})

            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue


def run_examples():
    """Run example queries."""
    print("=" * 60)
    print("SQL RAG Agent - Example Queries")
    print("=" * 60)
    print()

    # Check health
    if not health_check():
        print("\nError: API is not healthy. Exiting...")
        return

    print()

    examples = [
        "What tables are available in the database?",
        "Show me the schema of the customers table",
        "How many customers do we have?",
        "List the top 3 products by price",
        "What is the total value of all products in stock?",
    ]

    for i, question in enumerate(examples, 1):
        print(f"Example {i}: {question}")
        print("-" * 60)

        messages = [{"role": "user", "content": question}]
        chat_completion(messages, stream=False)

        print()
        input("Press Enter to continue...")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "examples":
        run_examples()
    else:
        interactive_chat()
