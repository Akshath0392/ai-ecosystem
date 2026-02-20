import logging

from observability import tracer, metrics, events, print_dashboard
from orchestrator import Orchestrator


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def print_result(result):
    print(f"\n{'='*60}")
    print(f"Problem:  {result.problem}")
    print(f"Strategy: {result.strategy}")
    print(f"Steps:    {result.steps_completed}")
    print(f"Tools:    {result.total_tool_calls}")
    print(f"Memories: {result.memories_recalled}")

    if result.routing_decisions:
        print(f"\nRouting decisions:")
        for i, rd in enumerate(result.routing_decisions):
            print(f"  [{i+1}] -> {rd.agent_name} ({rd.confidence:.0%}): {rd.reasoning}")

    for r in result.results:
        print(f"\n  Step {r.step.step_number}: {r.step.description}")
        print(f"  Routed to: {r.routed_to}")
        print(f"  Analysis: {r.analysis[:150]}...")
        print(f"  Result: {r.result}")
        if r.tool_calls:
            print(f"  Tools used:")
            for tc in r.tool_calls:
                print(f"    - {tc.tool_name}({tc.arguments}) -> {tc.result[:100]}")
    print(f"{'='*60}")


if __name__ == "__main__":
    setup_logging()

    ai = Orchestrator()

    # Complex problem — should route to plan_analyze_execute
    print("\n--- Problem 1: Complex (should plan + analyze + execute) ---")
    r1 = ai.run("Design a microservices migration strategy for our monolith")
    print_result(r1)

    # Analysis problem — should route to analyze_only
    print("\n--- Problem 2: Analysis (should skip planning) ---")
    r2 = ai.run("What are the trade-offs between REST and gRPC for internal APIs?")
    print_result(r2)

    # Simple task — should route to direct_execute
    print("\n--- Problem 3: Simple (should execute directly) ---")
    r3 = ai.run("Format the date 2025-01-15 as January 15, 2025")
    print_result(r3)

    print(f"\nMemory store: {ai.memory.count()} entries")

    # Print the full observability dashboard
    print_dashboard()
