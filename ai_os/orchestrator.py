import logging
import os
import time

from agents.planner import PlannerAgent
from agents.analyzer import AnalyzerAgent
from agents.executor import ExecutorAgent
from agents.registry import AgentCard, AgentRegistry
from agents.router import RouterAgent
from memory.store import MemoryStore
from observability.tracer import tracer
from observability.metrics import metrics
from observability.events import events
from schemas import (
    AnalysisResult,
    ExecutionResult,
    OrchestratorResult,
    PlanStep,
    RoutingDecision,
)
from tools.registry import ToolRegistry
from tools.calculator import CalculatorTool
from tools.datetime_tool import DateTimeTool
from tools.file_reader import FileReaderTool

logger = logging.getLogger("orchestrator")

DEFAULT_MEMORY_DIR = os.path.join(os.path.dirname(__file__), "memory", "chroma_db")


def build_default_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DateTimeTool())
    registry.register(FileReaderTool())
    return registry


class Orchestrator:

    def __init__(
        self,
        tool_registry: ToolRegistry = None,
        memory: MemoryStore = None,
    ):
        self.tool_registry = tool_registry or build_default_tools()
        self.memory = memory or MemoryStore(persist_dir=DEFAULT_MEMORY_DIR)

        # Create agents
        self.planner = PlannerAgent("planner", self.tool_registry, self.memory)
        self.analyzer = AnalyzerAgent("analyzer", self.tool_registry, self.memory)
        self.executor = ExecutorAgent("executor")

        # Build agent registry
        self.agent_registry = AgentRegistry()
        self.agent_registry.register(
            AgentCard(
                name="planner",
                description="Breaks complex problems into step-by-step plans using GPT-4.1",
                capabilities=["planning", "task breakdown", "scheduling", "strategy"],
                agent=self.planner,
                cost="medium",
            )
        )
        self.agent_registry.register(
            AgentCard(
                name="analyzer",
                description="Performs deep analysis and reasoning using Claude",
                capabilities=[
                    "analysis",
                    "reasoning",
                    "review",
                    "research",
                    "evaluation",
                ],
                agent=self.analyzer,
                cost="high",
            )
        )
        self.agent_registry.register(
            AgentCard(
                name="executor",
                description="Executes tasks directly with minimal overhead",
                capabilities=[
                    "execution",
                    "simple tasks",
                    "data formatting",
                    "direct action",
                ],
                agent=self.executor,
                cost="low",
            )
        )

        # Create router
        self.router = RouterAgent(self.agent_registry.describe_for_llm())

    def run(self, problem):
        # Start a new trace for this pipeline run
        root_span = tracer.start_trace(
            "pipeline",
            metadata={"problem": problem[:80]},
        )
        events.emit("pipeline_start", {"problem": problem})
        metrics.increment("pipeline.runs")

        logger.info("=== Pipeline started ===")
        logger.info("Problem: %s", problem)
        logger.info("Memory entries: %d", self.memory.count())
        start = time.time()

        # Step 1: Route the problem
        routing_plan = self.router.route_problem(problem)
        strategy = routing_plan.strategy
        metrics.increment(f"pipeline.strategy.{strategy}")

        # Step 2: Execute based on strategy
        if strategy == "plan_analyze_execute":
            results, routing_decisions = self._run_plan_analyze_execute(problem)
        elif strategy == "analyze_only":
            results, routing_decisions = self._run_analyze_only(problem)
        elif strategy == "direct_execute":
            results, routing_decisions = self._run_direct_execute(problem)
        else:
            logger.warning("Unknown strategy '%s', falling back to full pipeline", strategy)
            results, routing_decisions = self._run_plan_analyze_execute(problem)
            strategy = "plan_analyze_execute"

        # Step 3: Save to memory
        self._save_to_memory(problem, strategy, results)

        # Step 4: Build output
        total_tool_calls = sum(len(r.tool_calls) for r in results)
        memories_recalled = sum(
            len(self.memory.search(r.step.description, n_results=3))
            for r in results
        )

        output = OrchestratorResult(
            problem=problem,
            strategy=strategy,
            steps_completed=len(results),
            total_tool_calls=total_tool_calls,
            memories_recalled=memories_recalled,
            routing_decisions=routing_decisions,
            results=results,
        )

        elapsed = time.time() - start
        metrics.record_duration("pipeline.total_duration", elapsed)
        metrics.set_gauge("pipeline.last_steps", len(results))
        metrics.set_gauge("pipeline.last_tool_calls", total_tool_calls)

        # End the trace
        tracer.end_trace(
            status="ok",
            metadata={
                "strategy": strategy,
                "steps": len(results),
                "duration_s": round(elapsed, 3),
            },
        )
        events.emit("pipeline_end", {
            "problem": problem[:80],
            "strategy": strategy,
            "steps": len(results),
            "duration_s": round(elapsed, 3),
        })

        logger.info(
            "=== Pipeline finished [%s]: %d steps, %d tool calls in %.2fs ===",
            strategy,
            output.steps_completed,
            output.total_tool_calls,
            elapsed,
        )

        return output

    def _run_plan_analyze_execute(self, problem):
        """Full pipeline: plan -> route each step -> analyze -> execute."""
        logger.info("Strategy: plan_analyze_execute")

        plan = self.planner.run(problem)
        results = []
        routing_decisions = []

        for step in plan.steps:
            decision = self.router.route_step(step)
            routing_decisions.append(decision)

            card = self.agent_registry.get(decision.agent_name)
            if not card:
                logger.warning("Unknown agent '%s', falling back to analyzer", decision.agent_name)
                card = self.agent_registry.get("analyzer")

            if card.name == "executor":
                result = ExecutionResult(
                    step=step,
                    analysis="(skipped — routed directly to executor)",
                    result=f"Executed: {step.description}",
                    routed_to="executor",
                )
            elif card.name == "planner":
                sub_plan = self.planner.run(step.description)
                summary = "; ".join(s.description for s in sub_plan.steps)
                result = ExecutionResult(
                    step=step,
                    analysis=f"Sub-plan: {summary}",
                    result=f"Sub-planned into {len(sub_plan.steps)} steps",
                    routed_to="planner",
                )
            else:
                analysis = self.analyzer.run(step)
                execution = self.executor.run(analysis)
                result = ExecutionResult(
                    step=execution.step,
                    analysis=execution.analysis,
                    result=execution.result,
                    tool_calls=execution.tool_calls,
                    routed_to="analyzer",
                )

            results.append(result)

        return results, routing_decisions

    def _run_analyze_only(self, problem):
        """Skip planning, send the whole problem directly to the analyzer."""
        logger.info("Strategy: analyze_only")

        step = PlanStep(step_number=1, description=problem)
        decision = RoutingDecision(
            agent_name="analyzer",
            reasoning="analyze_only strategy — direct to analyzer",
            confidence=1.0,
        )

        analysis = self.analyzer.run(step)
        result = ExecutionResult(
            step=step,
            analysis=analysis.analysis,
            result="Analysis complete",
            tool_calls=analysis.tool_calls,
            routed_to="analyzer",
        )

        return [result], [decision]

    def _run_direct_execute(self, problem):
        """Skip planning and analysis, execute directly."""
        logger.info("Strategy: direct_execute")

        step = PlanStep(step_number=1, description=problem)
        decision = RoutingDecision(
            agent_name="executor",
            reasoning="direct_execute strategy — simple task",
            confidence=1.0,
        )

        result = ExecutionResult(
            step=step,
            analysis="(skipped — direct execution)",
            result=f"Executed: {problem}",
            routed_to="executor",
        )

        return [result], [decision]

    def _save_to_memory(self, problem, strategy, results):
        step_summaries = [
            f"Step {r.step.step_number}: {r.step.description} [-> {r.routed_to}]"
            for r in results
        ]
        plan_text = (
            f"Problem: {problem}\n"
            f"Strategy: {strategy}\n"
            f"Steps:\n" + "\n".join(step_summaries)
        )
        self.memory.add(plan_text, {"type": "plan", "agent": "orchestrator", "strategy": strategy})

        for r in results:
            if r.analysis and not r.analysis.startswith("(skipped"):
                content = (
                    f"Step: {r.step.description}\n"
                    f"Routed to: {r.routed_to}\n"
                    f"Analysis: {r.analysis[:500]}"
                )
                self.memory.add(
                    content,
                    {
                        "type": "analysis",
                        "agent": r.routed_to,
                        "step_number": str(r.step.step_number),
                    },
                )

        logger.info("Saved run to memory")
