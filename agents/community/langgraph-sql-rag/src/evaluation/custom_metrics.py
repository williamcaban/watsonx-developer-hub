"""
Custom evaluation metrics for SQL RAG agent.

Provides metrics similar to IBM watsonx.governance SDK but using open-source libraries.
"""

import re
from typing import Any, Dict, List

import textstat
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate


def text_reading_ease(answer: str) -> float:
    """
    Calculate Flesch Reading Ease score for the answer.

    Higher scores indicate easier readability:
    - 90-100: Very Easy (5th grade)
    - 80-90: Easy (6th grade)
    - 70-80: Fairly Easy (7th grade)
    - 60-70: Standard (8th-9th grade)
    - 50-60: Fairly Difficult (10th-12th grade)
    - 30-50: Difficult (college)
    - 0-30: Very Difficult (college graduate)

    Args:
        answer: The text to evaluate

    Returns:
        Flesch Reading Ease score (0-100)
    """
    if not answer or len(answer.strip()) == 0:
        return 0.0

    try:
        score = textstat.flesch_reading_ease(answer)
        # Normalize to 0-1 range for consistency with other metrics
        # 100 = easiest, 0 = hardest, so we keep as-is
        return max(0.0, min(100.0, score))
    except Exception:
        return 50.0  # Default to "standard" readability


def text_grade_level(answer: str) -> float:
    """
    Calculate the U.S. grade level required to understand the text.

    Uses Flesch-Kincaid Grade Level formula.

    Args:
        answer: The text to evaluate

    Returns:
        Grade level (e.g., 8.5 = 8th-9th grade level)
    """
    if not answer or len(answer.strip()) == 0:
        return 0.0

    try:
        grade = textstat.flesch_kincaid_grade(answer)
        return max(0.0, grade)
    except Exception:
        return 10.0  # Default to 10th grade level


def unsuccessful_request_metric(answer: str, question: str = None) -> float:
    """
    Detect if the request was unsuccessful (agent couldn't answer).

    Checks for common failure patterns:
    - Apologies or statements of inability
    - Error messages
    - Empty or very short responses
    - Requests for clarification

    Args:
        answer: The agent's answer
        question: The original question (optional)

    Returns:
        1.0 if unsuccessful, 0.0 if successful
    """
    if not answer or len(answer.strip()) < 10:
        return 1.0  # Too short to be useful

    answer_lower = answer.lower()

    # Patterns indicating failure
    failure_patterns = [
        r"i (?:cannot|can't|could not|couldn't) ",
        r"(?:i'm|i am) (?:sorry|unable|not able)",
        r"(?:i don't|i do not) (?:have access|know|understand)",
        r"error",
        r"failed",
        r"could not (?:find|retrieve|access)",
        r"no (?:data|results|information) (?:found|available)",
        r"(?:please|could you) (?:clarify|provide more|rephrase)",
    ]

    for pattern in failure_patterns:
        if re.search(pattern, answer_lower):
            return 1.0

    return 0.0  # Appears successful


def sql_correctness(
    answer: str,
    contexts: List[str],
    ground_truth_sql: str = None,
    llm: BaseChatModel = None,
) -> float:
    """
    Evaluate SQL query correctness.

    Checks:
    - SQL syntax validity
    - Semantic correctness compared to ground truth (if provided)
    - Use of appropriate SQL constructs

    Args:
        answer: The agent's answer
        contexts: Context including SQL queries used
        ground_truth_sql: Expected SQL query (optional)
        llm: LLM to use for semantic evaluation (optional)

    Returns:
        Correctness score (0-1)
    """
    # Extract SQL from contexts
    sql_queries = []
    for ctx in contexts:
        # Look for SQL patterns
        sql_match = re.search(r"(?:SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\s+.+", ctx, re.IGNORECASE | re.DOTALL)
        if sql_match:
            sql_queries.append(sql_match.group(0))

    if not sql_queries:
        # No SQL found in contexts, check if question required SQL
        if "sql" in answer.lower() or "query" in answer.lower():
            return 0.0  # Expected SQL but found none
        return 0.5  # Might not have needed SQL

    # Basic syntax check
    sql = sql_queries[0]  # Use first query
    score = 0.0

    # Check for basic SQL structure
    if re.search(r"\bSELECT\b", sql, re.IGNORECASE):
        score += 0.3

        # Check for FROM clause
        if re.search(r"\bFROM\b", sql, re.IGNORECASE):
            score += 0.2

        # Check for proper structure (no obvious syntax errors)
        if ";" not in sql or sql.strip().endswith(";"):
            score += 0.2

    # If ground truth provided and LLM available, do semantic comparison
    if ground_truth_sql and llm:
        try:
            prompt = ChatPromptTemplate.from_template(
                """Compare these two SQL queries and rate their semantic similarity (0-1).

Query 1 (generated): {generated_sql}
Query 2 (expected): {expected_sql}

Consider:
- Do they retrieve the same data?
- Do they use similar logic?
- Are they functionally equivalent?

Return only a number between 0 and 1."""
            )

            result = llm.invoke(
                prompt.format(generated_sql=sql, expected_sql=ground_truth_sql)
            )
            semantic_score = float(result.content.strip())
            score = (score + semantic_score) / 2
        except Exception:
            pass  # Fall back to syntactic score

    return min(1.0, max(0.0, score))


def sql_efficiency(contexts: List[str]) -> float:
    """
    Evaluate SQL query efficiency.

    Checks for:
    - Use of indexes (mentioned in contexts)
    - Appropriate use of JOINs
    - Use of LIMIT clauses
    - Avoidance of SELECT *

    Args:
        contexts: Context including SQL queries used

    Returns:
        Efficiency score (0-1)
    """
    # Extract SQL from contexts
    sql_queries = []
    for ctx in contexts:
        sql_match = re.search(r"(?:SELECT|INSERT|UPDATE|DELETE)\s+.+", ctx, re.IGNORECASE | re.DOTALL)
        if sql_match:
            sql_queries.append(sql_match.group(0))

    if not sql_queries:
        return 0.5  # Neutral if no SQL

    sql = sql_queries[0].upper()
    score = 0.0

    # Positive indicators
    if "LIMIT" in sql:
        score += 0.3  # Good practice to limit results

    if "WHERE" in sql:
        score += 0.2  # Filtering is efficient

    if re.search(r"SELECT\s+(?!.*\*)", sql):
        score += 0.2  # Selecting specific columns, not *

    if "INDEX" in sql or "JOIN" in sql:
        score += 0.2  # Using joins (usually more efficient than subqueries)

    # Negative indicators
    if "SELECT *" in sql:
        score -= 0.2  # SELECT * is inefficient

    if sql.count("SELECT") > 3:
        score -= 0.2  # Multiple nested subqueries might be inefficient

    return min(1.0, max(0.0, score))


def calculate_custom_metrics(
    answer: str,
    question: str,
    contexts: List[str] = None,
    ground_truth_sql: str = None,
    llm: BaseChatModel = None,
) -> Dict[str, float]:
    """
    Calculate all custom metrics for an answer.

    Args:
        answer: The agent's answer
        question: The original question
        contexts: Context including SQL queries (optional)
        ground_truth_sql: Expected SQL query (optional)
        llm: LLM for semantic evaluation (optional)

    Returns:
        Dictionary of metric scores
    """
    metrics = {
        "text_reading_ease": text_reading_ease(answer),
        "text_grade_level": text_grade_level(answer),
        "unsuccessful_request": unsuccessful_request_metric(answer, question),
    }

    if contexts:
        metrics["sql_correctness"] = sql_correctness(
            answer, contexts, ground_truth_sql, llm
        )
        metrics["sql_efficiency"] = sql_efficiency(contexts)

    return metrics
