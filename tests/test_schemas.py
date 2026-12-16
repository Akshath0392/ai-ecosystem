"""Tests for ai_os/schemas.py — Pydantic data models."""

import pytest
from pydantic import ValidationError

from schemas import (
    AnalysisResult,
    ExecutionResult,
    MemoryEntry,
    OrchestratorResult,
    PlannerOutput,
    PlanStep,
    RoutingDecision,
    RoutingPlan,
    ToolCall,
)


# ---------------------------------------------------------------------------
# PlanStep
# ---------------------------------------------------------------------------

class TestPlanStep:
    def test_valid_plan_step(self):
        step = PlanStep(step_number=1, description="Analyze data")
        assert step.step_number == 1
        assert step.description == "Analyze data"

    def test_plan_step_requires_all_fields(self):
        with pytest.raises(ValidationError):
            PlanStep(step_number=1)

    def test_plan_step_zero_step_number(self):
        step = PlanStep(step_number=0, description="Zero step")
        assert step.step_number == 0

    def test_plan_step_empty_description(self):
        step = PlanStep(step_number=1, description="")
        assert step.description == ""


# ---------------------------------------------------------------------------
# PlannerOutput
# ---------------------------------------------------------------------------

class TestPlannerOutput:
    def test_valid_planner_output(self):
        steps = [
            PlanStep(step_number=1, description="Step A"),
            PlanStep(step_number=2, description="Step B"),
        ]
        output = PlannerOutput(problem="Build a thing", steps=steps)
        assert output.problem == "Build a thing"
        assert len(output.steps) == 2

    def test_planner_output_empty_steps(self):
        output = PlannerOutput(problem="Noop", steps=[])
        assert output.steps == []

    def test_planner_output_missing_problem(self):
        with pytest.raises(ValidationError):
            PlannerOutput(steps=[])


# ---------------------------------------------------------------------------
# ToolCall
# ---------------------------------------------------------------------------

class TestToolCall:
    def test_valid_tool_call(self):
        tc = ToolCall(
            tool_name="calculator",
            arguments={"expression": "2+2"},
            result="4",
        )
        assert tc.tool_name == "calculator"
        assert tc.arguments == {"expression": "2+2"}
        assert tc.result == "4"

    def test_tool_call_empty_arguments(self):
        tc = ToolCall(tool_name="get_datetime", arguments={}, result="now")
        assert tc.arguments == {}


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------

class TestMemoryEntry:
    def test_valid_memory_entry(self):
        entry = MemoryEntry(
            id="abc123",
            content="Some stored text",
            metadata={"type": "plan"},
        )
        assert entry.id == "abc123"
        assert entry.score == 0.0  # default

    def test_memory_entry_custom_score(self):
        entry = MemoryEntry(
            id="x", content="c", metadata={}, score=0.95
        )
        assert entry.score == 0.95


# ---------------------------------------------------------------------------
# RoutingDecision / RoutingPlan
# ---------------------------------------------------------------------------

class TestRoutingDecision:
    def test_valid_routing_decision(self):
        rd = RoutingDecision(
            agent_name="analyzer",
            reasoning="Needs deep analysis",
            confidence=0.85,
        )
        assert rd.agent_name == "analyzer"
        assert rd.confidence == 0.85

    def test_routing_decision_missing_field(self):
        with pytest.raises(ValidationError):
            RoutingDecision(agent_name="analyzer", reasoning="reason")


class TestRoutingPlan:
    def test_valid_routing_plan(self):
        plan = RoutingPlan(
            strategy="plan_analyze_execute",
            reasoning="Complex problem",
        )
        assert plan.strategy == "plan_analyze_execute"
        assert plan.step_routes == []

    def test_routing_plan_with_step_routes(self):
        rd = RoutingDecision(
            agent_name="executor",
            reasoning="Simple",
            confidence=0.9,
        )
        plan = RoutingPlan(
            strategy="direct_execute",
            reasoning="Quick job",
            step_routes=[rd],
        )
        assert len(plan.step_routes) == 1


# ---------------------------------------------------------------------------
# AnalysisResult / ExecutionResult
# ---------------------------------------------------------------------------

class TestAnalysisResult:
    def test_valid_analysis_result(self):
        step = PlanStep(step_number=1, description="Analyze X")
        ar = AnalysisResult(step=step, analysis="Deep analysis text")
        assert ar.analysis == "Deep analysis text"
        assert ar.tool_calls == []

    def test_analysis_result_with_tool_calls(self):
        step = PlanStep(step_number=1, description="Compute")
        tc = ToolCall(tool_name="calculator", arguments={"expression": "1+1"}, result="2")
        ar = AnalysisResult(step=step, analysis="Done", tool_calls=[tc])
        assert len(ar.tool_calls) == 1


class TestExecutionResult:
    def test_valid_execution_result(self):
        step = PlanStep(step_number=1, description="Execute step")
        er = ExecutionResult(
            step=step,
            analysis="Analysis text",
            result="Executed: Execute step",
        )
        assert er.result == "Executed: Execute step"
        assert er.routed_to == ""
        assert er.tool_calls == []

    def test_execution_result_with_routing(self):
        step = PlanStep(step_number=1, description="X")
        er = ExecutionResult(
            step=step,
            analysis="Analysis",
            result="Done",
            routed_to="executor",
        )
        assert er.routed_to == "executor"


# ---------------------------------------------------------------------------
# OrchestratorResult
# ---------------------------------------------------------------------------

class TestOrchestratorResult:
    def test_valid_orchestrator_result(self):
        step = PlanStep(step_number=1, description="Only step")
        er = ExecutionResult(
            step=step,
            analysis="a",
            result="r",
        )
        rd = RoutingDecision(
            agent_name="analyzer",
            reasoning="reason",
            confidence=0.9,
        )
        output = OrchestratorResult(
            problem="Test problem",
            strategy="analyze_only",
            steps_completed=1,
            total_tool_calls=0,
            memories_recalled=0,
            routing_decisions=[rd],
            results=[er],
        )
        assert output.problem == "Test problem"
        assert output.steps_completed == 1

    def test_orchestrator_result_missing_field(self):
        with pytest.raises(ValidationError):
            OrchestratorResult(
                problem="P",
                strategy="direct_execute",
                # missing the rest
            )
