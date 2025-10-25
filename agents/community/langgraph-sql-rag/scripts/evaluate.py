#!/usr/bin/env python3
"""
IBM-independent evaluation script using RAGAS for agent evaluation.

This script provides similar functionality to:
    watsonx-ai template eval --tests test.jsonl --metrics answer_similarity,answer_relevance --evaluator llm_as_judge

Usage:
    python scripts/evaluate.py --tests test.jsonl --metrics answer_relevancy,faithfulness
    python scripts/evaluate.py --tests test.jsonl --metrics all --evaluator gpt-4
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    answer_similarity,
    context_precision,
    context_recall,
    faithfulness,
)

from src.langgraph_sql_rag.agent import get_graph_closure
from src.langgraph_sql_rag.llm_factory import create_chat_model

# Load environment variables
load_dotenv()

# Available RAGAS metrics
AVAILABLE_METRICS = {
    "answer_relevancy": answer_relevancy,
    "answer_similarity": answer_similarity,
    "answer_correctness": answer_correctness,
    "faithfulness": faithfulness,
    "context_precision": context_precision,
    "context_recall": context_recall,
}

# Metrics that require ground truth
GROUND_TRUTH_METRICS = {
    "answer_correctness",
    "answer_similarity",
    "context_recall",
}

# Metrics that require context
CONTEXT_METRICS = {
    "faithfulness",
    "context_precision",
    "context_recall",
}


class AgentEvaluator:
    """Evaluates SQL RAG agent using RAGAS metrics."""

    def __init__(
        self,
        llm_provider: str = None,
        llm_model: str = None,
        llm_api_key: str = None,
        evaluator_provider: str = None,
        evaluator_model: str = None,
        evaluator_api_key: str = None,
    ):
        """
        Initialize the agent evaluator.

        Args:
            llm_provider: LLM provider for the agent (openai, anthropic, ollama)
            llm_model: Model ID for the agent
            llm_api_key: API key for the LLM
            evaluator_provider: LLM provider for evaluation (default: same as agent)
            evaluator_model: Model to use for evaluation (default: same as agent)
            evaluator_api_key: API key for evaluator (default: same as agent)
        """
        # Agent LLM configuration
        self.llm_config = {
            "provider": llm_provider or os.getenv("LLM_PROVIDER", "openai"),
            "model_id": llm_model or os.getenv("LLM_MODEL_ID", "gpt-4"),
            "temperature": 0.01,
            "api_key": llm_api_key or os.getenv("OPENAI_API_KEY"),
        }

        # Evaluator LLM configuration
        self.evaluator_config = {
            "provider": evaluator_provider or os.getenv("EVALUATOR_PROVIDER") or self.llm_config["provider"],
            "model_id": evaluator_model or os.getenv("EVALUATOR_MODEL_ID") or self.llm_config["model_id"],
            "temperature": float(os.getenv("EVALUATOR_TEMPERATURE", "0.0")),
            "api_key": evaluator_api_key or os.getenv("EVALUATOR_API_KEY") or self.llm_config["api_key"],
        }

        # Tool configuration
        self.tool_config = {
            "db_uri": os.getenv("DATABASE_URL"),
            "schema": os.getenv("DB_SCHEMA"),
            "include_tables": os.getenv("DB_INCLUDE_TABLES", "").split(",")
            if os.getenv("DB_INCLUDE_TABLES")
            else None,
        }

        # Initialize agent graph
        print(f"Initializing agent with {self.llm_config['provider']} ({self.llm_config['model_id']})...")
        graph_closure = get_graph_closure(self.llm_config, self.tool_config)
        self.graph = graph_closure()

        # Create evaluator LLM for RAGAS
        print(f"Using evaluator: {self.evaluator_config['provider']} ({self.evaluator_config['model_id']})")
        self.evaluator_llm = create_chat_model(
            provider=self.evaluator_config["provider"],
            model_id=self.evaluator_config["model_id"],
            temperature=self.evaluator_config["temperature"],
            api_key=self.evaluator_config["api_key"],
        )

    def run_agent(self, question: str, system_message: str = None) -> Dict[str, Any]:
        """
        Run the agent on a single question.

        Args:
            question: User question
            system_message: Optional system message

        Returns:
            Dictionary with answer, context, and metadata
        """
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=question))

        # Invoke agent
        result = self.graph.invoke({"messages": messages})

        # Extract answer
        answer = result["messages"][-1].content

        # Extract context (SQL queries and results if available)
        contexts = []
        metadata = {}

        # Look for SQL-related information in the result
        for msg in result["messages"]:
            if hasattr(msg, "additional_kwargs"):
                # Check for tool calls or SQL queries
                if "tool_calls" in msg.additional_kwargs:
                    for tool_call in msg.additional_kwargs["tool_calls"]:
                        if "function" in tool_call:
                            contexts.append(
                                f"Tool: {tool_call['function'].get('name', 'unknown')}"
                            )

        # If we have final_sql_query metadata, add it
        if "final_sql_query" in result:
            metadata["sql_query"] = result["final_sql_query"]
            contexts.append(f"SQL Query: {result['final_sql_query']}")

        return {
            "answer": answer,
            "contexts": contexts if contexts else ["No explicit context available"],
            "metadata": metadata,
        }

    def load_test_data(self, test_file: str) -> List[Dict[str, Any]]:
        """
        Load test data from JSONL file.

        Expected format:
        {
            "question": "What are the top 5 customers by revenue?",
            "ground_truth": "The top 5 customers are...",  # Optional
            "contexts": ["..."],  # Optional
            "system_message": "..."  # Optional
        }

        Args:
            test_file: Path to JSONL file

        Returns:
            List of test cases
        """
        test_cases = []
        with open(test_file, "r") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    test_case = json.loads(line.strip())
                    if "question" not in test_case:
                        print(
                            f"Warning: Line {line_num} missing 'question' field, skipping"
                        )
                        continue
                    test_cases.append(test_case)
                except json.JSONDecodeError as e:
                    print(f"Error parsing line {line_num}: {e}")
                    continue

        return test_cases

    def evaluate(
        self, test_file: str, metrics: List[str] = None, verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate agent on test cases using RAGAS.

        Args:
            test_file: Path to JSONL test file
            metrics: List of metric names to compute (default: all available)
            verbose: Print progress information

        Returns:
            Evaluation results dictionary
        """
        # Load test data
        if verbose:
            print(f"\nLoading test data from {test_file}...")
        test_cases = self.load_test_data(test_file)
        if not test_cases:
            raise ValueError(f"No valid test cases found in {test_file}")

        if verbose:
            print(f"Loaded {len(test_cases)} test cases")

        # Determine which metrics to use
        if metrics is None or "all" in metrics:
            selected_metrics = list(AVAILABLE_METRICS.values())
            metric_names = list(AVAILABLE_METRICS.keys())
        else:
            selected_metrics = []
            metric_names = []
            for m in metrics:
                if m in AVAILABLE_METRICS:
                    selected_metrics.append(AVAILABLE_METRICS[m])
                    metric_names.append(m)
                else:
                    print(
                        f"Warning: Unknown metric '{m}', available: {list(AVAILABLE_METRICS.keys())}"
                    )

        if not selected_metrics:
            raise ValueError("No valid metrics selected")

        # Check if any metric requires ground truth
        requires_ground_truth = any(m in GROUND_TRUTH_METRICS for m in metric_names)
        requires_context = any(m in CONTEXT_METRICS for m in metric_names)

        # Run agent on all test cases
        if verbose:
            print(f"\nRunning agent on {len(test_cases)} test cases...")

        evaluation_data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for i, test_case in enumerate(test_cases, 1):
            if verbose:
                print(f"  [{i}/{len(test_cases)}] Processing: {test_case['question'][:60]}...")

            # Run agent
            result = self.run_agent(
                test_case["question"], test_case.get("system_message")
            )

            evaluation_data["question"].append(test_case["question"])
            evaluation_data["answer"].append(result["answer"])

            # Handle contexts
            if "contexts" in test_case:
                evaluation_data["contexts"].append(test_case["contexts"])
            else:
                evaluation_data["contexts"].append(result["contexts"])

            # Handle ground truth
            if requires_ground_truth:
                if "ground_truth" in test_case:
                    evaluation_data["ground_truth"].append(test_case["ground_truth"])
                else:
                    print(
                        f"  Warning: Test case {i} missing 'ground_truth' required for selected metrics"
                    )
                    evaluation_data["ground_truth"].append("")

        # Create dataset for RAGAS
        dataset = Dataset.from_dict(evaluation_data)

        # Run RAGAS evaluation
        if verbose:
            print(f"\nRunning RAGAS evaluation with metrics: {', '.join(metric_names)}...")

        try:
            results = evaluate(dataset, metrics=selected_metrics, llm=self.evaluator_llm)

            if verbose:
                print("\n" + "=" * 70)
                print("EVALUATION RESULTS")
                print("=" * 70)
                for metric_name in metric_names:
                    if metric_name in results:
                        score = results[metric_name]
                        print(f"{metric_name:.<50} {score:.4f}")
                print("=" * 70)

            return {
                "overall_scores": {k: v for k, v in results.items() if k in metric_names},
                "dataset": evaluation_data,
                "num_test_cases": len(test_cases),
                "metrics_used": metric_names,
            }

        except Exception as e:
            print(f"\nError during RAGAS evaluation: {e}")
            print("\nTip: Make sure you have:")
            print("  1. Valid API keys configured (OPENAI_API_KEY)")
            print("  2. Test cases with required fields for selected metrics")
            print("  3. Database connection configured properly")
            raise


def main():
    """Main entry point for evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate SQL RAG agent using RAGAS metrics (IBM-independent)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate with default metrics (all)
  python scripts/evaluate.py --tests test.jsonl

  # Evaluate with specific metrics
  python scripts/evaluate.py --tests test.jsonl --metrics answer_relevancy,faithfulness

  # Use configured evaluator from .env (llm_as_judge)
  python scripts/evaluate.py --tests test.jsonl --evaluator llm_as_judge

  # Use specific evaluator model
  python scripts/evaluate.py --tests test.jsonl --evaluator gpt-4-turbo

Available metrics:
  - answer_relevancy: How relevant the answer is to the question
  - answer_similarity: Semantic similarity to ground truth (requires ground_truth)
  - answer_correctness: Correctness compared to ground truth (requires ground_truth)
  - faithfulness: How faithful the answer is to the context (requires contexts)
  - context_precision: Precision of retrieved context (requires contexts + ground_truth)
  - context_recall: Recall of retrieved context (requires contexts + ground_truth)
        """,
    )

    parser.add_argument(
        "--tests",
        required=True,
        help="Path to JSONL file containing test cases",
    )

    parser.add_argument(
        "--metrics",
        default="all",
        help="Comma-separated list of metrics to evaluate (default: all). "
        f"Available: {', '.join(AVAILABLE_METRICS.keys())}",
    )

    parser.add_argument(
        "--evaluator",
        default=None,
        help="Model to use for evaluation. Use 'llm_as_judge' to use configured evaluator from .env, "
        "or specify a model name (e.g., 'gpt-4-turbo'). Default: same as agent model.",
    )

    parser.add_argument(
        "--llm-provider",
        default=None,
        help="LLM provider for agent (default: from env LLM_PROVIDER or 'openai')",
    )

    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model for agent (default: from env LLM_MODEL_ID or 'gpt-4')",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output file to save detailed results (JSON format)",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    # Parse metrics
    if args.metrics == "all":
        metrics = None
    else:
        metrics = [m.strip() for m in args.metrics.split(",")]

    # Handle evaluator configuration
    evaluator_provider = None
    evaluator_model = None
    evaluator_api_key = None

    if args.evaluator == "llm_as_judge":
        # Use evaluator configuration from .env
        # The AgentEvaluator will automatically use EVALUATOR_* env vars
        pass
    elif args.evaluator:
        # Specific model provided, infer provider from model name
        evaluator_model = args.evaluator
        # Provider will be inferred or default to agent provider

    # Create evaluator
    try:
        evaluator = AgentEvaluator(
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            evaluator_provider=evaluator_provider,
            evaluator_model=evaluator_model,
            evaluator_api_key=evaluator_api_key,
        )
    except Exception as e:
        print(f"Error initializing evaluator: {e}")
        print("\nMake sure you have:")
        print("  1. Set up environment variables in .env file")
        print("  2. Configured database connection (DATABASE_URL)")
        print("  3. Set LLM API keys (OPENAI_API_KEY, etc.)")
        sys.exit(1)

    # Run evaluation
    try:
        results = evaluator.evaluate(
            args.tests, metrics=metrics, verbose=not args.quiet
        )

        # Save detailed results if requested
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            if not args.quiet:
                print(f"\nDetailed results saved to: {args.output}")

        # Exit with success
        sys.exit(0)

    except Exception as e:
        print(f"\nEvaluation failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
