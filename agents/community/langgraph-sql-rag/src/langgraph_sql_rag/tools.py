"""SQL tools for LangGraph agent."""
import os
from typing import Optional
from langchain_core.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit


def create_sql_tools(
    llm: BaseChatModel,
    db_uri: Optional[str] = None,
    schema: Optional[str] = None,
    include_tables: Optional[list[str]] = None,
    sample_rows_in_table_info: int = 3,
) -> list[BaseTool]:
    """
    Create SQL database tools for the agent.

    Args:
        llm: Language model for the SQL toolkit
        db_uri: Database connection string (postgresql://user:pass@host:port/db)
        schema: Database schema to use (optional, defaults to public for PostgreSQL)
        include_tables: List of tables to include (empty = all tables)
        sample_rows_in_table_info: Number of sample rows to include in table info

    Returns:
        List of SQL database tools
    """
    # Get database URI from environment if not provided
    db_uri = db_uri or os.getenv("DATABASE_URL")

    if not db_uri:
        raise ValueError(
            "Database URI not provided. Set DATABASE_URL environment variable "
            "or pass db_uri parameter."
        )

    # Create SQLDatabase instance
    sql_database = SQLDatabase.from_uri(
        db_uri,
        schema=schema,
        include_tables=include_tables or [],
        sample_rows_in_table_info=sample_rows_in_table_info,
    )

    # Create SQL toolkit
    toolkit = SQLDatabaseToolkit(db=sql_database, llm=llm)

    # Return tools
    return toolkit.get_tools()


def create_sql_tools_from_config(
    llm: BaseChatModel,
    db_config: dict,
) -> list[BaseTool]:
    """
    Create SQL tools from a configuration dictionary.

    Args:
        llm: Language model for the SQL toolkit
        db_config: Database configuration dict

    Returns:
        List of SQL database tools
    """
    # Option 1: Use DATABASE_URL from environment
    db_uri = os.getenv("DATABASE_URL")

    # Option 2: Build connection string from separate parameters
    if not db_uri and all(
        k in db_config for k in ["host", "port", "name", "user", "password"]
    ):
        dialect = db_config.get("dialect", "postgresql")
        driver = "psycopg2" if dialect == "postgresql" else None
        driver_str = f"+{driver}" if driver else ""

        db_uri = (
            f"{dialect}{driver_str}://{db_config['user']}:{db_config['password']}"
            f"@{db_config['host']}:{db_config['port']}/{db_config['name']}"
        )

    return create_sql_tools(
        llm=llm,
        db_uri=db_uri,
        schema=db_config.get("schema"),
        include_tables=db_config.get("include_tables"),
        sample_rows_in_table_info=db_config.get("sample_rows_in_table_info", 3),
    )
