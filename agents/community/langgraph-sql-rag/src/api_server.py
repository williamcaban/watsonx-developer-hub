"""FastAPI server for SQL RAG agent - OpenAI-compatible API."""
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph_sql_rag.agent import create_agent_graph, load_config

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global agent graph (initialized at startup)
agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for FastAPI application."""
    global agent_graph

    logger.info("Initializing SQL RAG agent...")
    try:
        # Initialize agent graph at startup
        agent_graph = create_agent_graph()
        logger.info("Agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        raise

    yield

    # Cleanup (if needed)
    logger.info("Shutting down SQL RAG agent...")


# Load configuration
config = load_config()
api_config = config.get("api", {})
cors_config = api_config.get("cors", {})

# Create FastAPI app
app = FastAPI(
    title="SQL RAG Agent API",
    description="LangGraph SQL RAG Agent - OpenAI-compatible API",
    version="0.2.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_config.get("allow_origins", ["*"]),
    allow_credentials=cors_config.get("allow_credentials", True),
    allow_methods=cors_config.get("allow_methods", ["*"]),
    allow_headers=cors_config.get("allow_headers", ["*"]),
)


# Pydantic models
class Message(BaseModel):
    """Chat message."""

    role: str = Field(..., description="Role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat completion request."""

    messages: list[Message] = Field(..., description="List of messages")
    stream: bool = Field(default=False, description="Enable streaming")


class ChatChoice(BaseModel):
    """Chat completion choice."""

    index: int = 0
    message: Optional[Message] = None
    delta: Optional[Message] = None


class ChatResponse(BaseModel):
    """Chat completion response."""

    choices: list[ChatChoice]


def convert_to_langchain_message(msg: Message):
    """Convert API message to LangChain message."""
    if msg.role == "system":
        return SystemMessage(content=msg.content)
    elif msg.role == "assistant":
        return AIMessage(content=msg.content)
    else:
        return HumanMessage(content=msg.content)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "agent_initialized": agent_graph is not None,
    }


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completion(request: ChatRequest):
    """
    OpenAI-compatible chat completion endpoint.

    Synchronous endpoint that returns the complete response.
    """
    if agent_graph is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    if request.stream:
        # Redirect to streaming endpoint
        return StreamingResponse(
            chat_completion_stream_generator(request),
            media_type="text/event-stream",
        )

    try:
        # Convert messages
        messages = [convert_to_langchain_message(m) for m in request.messages]

        # Invoke agent
        logger.info(f"Processing request with {len(messages)} messages")
        answer = agent_graph.invoke({"messages": messages})

        # Extract final message
        last_message = answer["messages"][-1]

        return ChatResponse(
            choices=[
                ChatChoice(
                    index=0,
                    message=Message(role="assistant", content=last_message.content),
                )
            ]
        )

    except Exception as e:
        logger.error(f"Error processing request: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def chat_completion_stream_generator(
    request: ChatRequest,
) -> AsyncGenerator[str, None]:
    """Generator for streaming chat completion."""
    if agent_graph is None:
        error_chunk = {"error": "Agent not initialized"}
        yield f"data: {json.dumps(error_chunk)}\n\n"
        return

    try:
        # Convert messages
        messages = [convert_to_langchain_message(m) for m in request.messages]

        # Stream agent responses
        logger.info(f"Processing streaming request with {len(messages)} messages")

        last_update = None
        from_tool_evaluation = False

        for chunk_type, data in agent_graph.stream(
            {"messages": messages}, stream_mode=["updates", "messages"]
        ):
            if chunk_type == "messages":
                # Check if we're coming from a tool call
                if last_update is not None:
                    agent_messages = last_update.get("agent", {}).get("messages", [])
                    if agent_messages and hasattr(agent_messages[0], "additional_kwargs"):
                        tool_calls = agent_messages[0].additional_kwargs.get(
                            "tool_calls"
                        )
                        if tool_calls:
                            from_tool_evaluation = True

                # Only yield content if not from tool evaluation
                if (delta := data[0].content) and not from_tool_evaluation:
                    chunk_response = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": delta},
                            }
                        ]
                    }
                    yield f"data: {json.dumps(chunk_response)}\n\n"

            else:
                last_update = data
                from_tool_evaluation = False

        # Send done signal
        yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error(f"Error in streaming: {e}", exc_info=True)
        error_chunk = {"error": str(e)}
        yield f"data: {json.dumps(error_chunk)}\n\n"


@app.post("/v1/chat/completions/stream")
async def chat_completion_stream(request: ChatRequest):
    """
    OpenAI-compatible streaming chat completion endpoint.

    Returns Server-Sent Events (SSE) stream.
    """
    return StreamingResponse(
        chat_completion_stream_generator(request),
        media_type="text/event-stream",
    )


if __name__ == "__main__":
    import uvicorn

    # Get configuration
    host = api_config.get("host", "0.0.0.0")
    port = api_config.get("port", 8000)
    reload = api_config.get("reload", False)
    workers = api_config.get("workers", 1)
    log_level = api_config.get("log_level", "info")

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level=log_level,
    )
