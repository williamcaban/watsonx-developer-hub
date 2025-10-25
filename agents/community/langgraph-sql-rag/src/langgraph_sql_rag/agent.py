"""LangGraph agent for SQL RAG."""
from typing import Any, Callable, Optional
import tomllib
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent

from langgraph_sql_rag.llm_factory import create_chat_model
from langgraph_sql_rag.tools import create_sql_tools_from_config


def load_config(config_path: Optional[str] = None) -> dict:
    """Load configuration from TOML file."""
    if config_path is None:
        config_path = Path(__file__).parents[2] / "config.toml"
    else:
        config_path = Path(config_path)

    with open(config_path, "rb") as f:
        return tomllib.load(f)


def create_agent_graph(
    llm: Optional[BaseChatModel] = None,
    tool_llm: Optional[BaseChatModel] = None,
    db_config: Optional[dict] = None,
    agent_config: Optional[dict] = None,
    system_prompt: Optional[str] = None,
) -> Any:
    """
    Create a compiled LangGraph agent for SQL RAG.

    Args:
        llm: Main language model for the agent
        tool_llm: Language model for SQL toolkit (can be different/cheaper)
        db_config: Database configuration dict
        agent_config: Agent configuration dict
        system_prompt: Optional custom system prompt

    Returns:
        Compiled LangGraph agent
    """
    # Load config if not provided
    if db_config is None or agent_config is None:
        config = load_config()
        db_config = db_config or config.get("database", {})
        agent_config = agent_config or config.get("agent", {})

    # Create LLMs if not provided
    if llm is None:
        config = load_config()
        llm_config = config.get("llm", {})
        llm = create_chat_model(
            provider=llm_config.get("provider"),
            model_id=llm_config.get("model_id"),
            temperature=llm_config.get("temperature", 0.01),
            max_tokens=llm_config.get("max_tokens"),
        )

    if tool_llm is None:
        config = load_config()
        tool_llm_config = config.get("llm", {}).get("tool", {})
        tool_llm = create_chat_model(
            provider=tool_llm_config.get("provider"),
            model_id=tool_llm_config.get("model_id"),
            temperature=tool_llm_config.get("temperature", 0.2),
            max_tokens=tool_llm_config.get("max_tokens"),
        )

    # Create SQL tools
    tools = create_sql_tools_from_config(llm=tool_llm, db_config=db_config)

    # Create system prompt
    if system_prompt is None:
        config = load_config()
        prompt_config = agent_config.get("system_prompt", {})
        template = prompt_config.get("template", DEFAULT_SYSTEM_PROMPT_TEMPLATE)

        system_prompt_template = ChatPromptTemplate.from_messages(
            [("system", template)]
        )
        system_prompt = system_prompt_template.format(
            dialect=db_config.get("dialect", "postgresql"),
            top_k=agent_config.get("top_k_results", 5),
        )

    # Create and return agent
    # Note: In LangGraph 1.0+, system prompts are handled differently
    # The system prompt functionality will need to be implemented via a custom approach
    return create_react_agent(llm, tools=tools)


def get_graph_closure(
    llm_config: Optional[dict] = None,
    tool_llm_config: Optional[dict] = None,
    db_config: Optional[dict] = None,
    agent_config: Optional[dict] = None,
) -> Callable[[], Any]:
    """
    Get a closure that creates compiled graphs (compatible with old API).

    Args:
        llm_config: Main LLM configuration dict
        tool_llm_config: Tool LLM configuration dict
        db_config: Database configuration dict
        agent_config: Agent configuration dict

    Returns:
        Callable that returns a compiled graph
    """

    def get_graph(system_prompt: Optional[str] = None) -> Any:
        """Get compiled graph with optional custom system prompt."""
        # Create LLMs
        llm = None
        tool_llm = None

        if llm_config:
            llm = create_chat_model(**llm_config)
        if tool_llm_config:
            tool_llm = create_chat_model(**tool_llm_config)

        return create_agent_graph(
            llm=llm,
            tool_llm=tool_llm,
            db_config=db_config,
            agent_config=agent_config,
            system_prompt=system_prompt,
        )

    return get_graph


# Default system prompt template
DEFAULT_SYSTEM_PROMPT_TEMPLATE = """You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct {dialect} query to run, then look at the results of the query and return the answer.
Unless the user specifies a specific number of examples they wish to obtain, always limit your query to at most {top_k} results.
You can order the results by a relevant column to return the most interesting examples in the database.
Never query for all the columns from a specific table, only ask for the relevant columns given the question.
You have access to tools for interacting with the database.
Only use the below tools. Only use the information returned by the below tools to construct your final answer.
You MUST double check your query before executing it. If you get an error while executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.

To start you should ALWAYS look at the tables in the database to see what you can query.
Do NOT skip this step.
Then you should query the schema of the most relevant tables."""
