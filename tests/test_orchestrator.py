"""Tests for ai_os/orchestrator.py — the top-level pipeline."""

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memory.store import MemoryStore
from schemas import (
    AnalysisResult,
    ExecutionResult,
    OrchestratorResult,
    PlanStep,
    PlannerOutput,
    RoutingDecision,
    RoutingPlan,
    ToolCall,
)
from tools.calculator import CalculatorTool
from tools.datetime_tool import DateTimeTool
from tools.file_reader import FileReaderTool
from tools.registry import ToolRegistry


def _build_tool_registry():
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DateTimeTool())
    registry.register(FileReaderTool())
    return registry


def _build_memory():
    return MemoryStore(persist_dir=None, collection_name=f"test_orch_{uuid.uuid4().hex[:8]}")


def _make_chat_response(content, tool_calls=None):
    """Build a mock OpenAI chat completion response."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


# ---------------------------------------------------------------------------
# build_default_tools
# ---------------------------------------------------------------------------

class TestBuildDefaultTools:
    def test_build_default_tools(self):
        from orchestrator import build_default_tools

        registry = build_default_tools()
        assert len(registry) == 3
        assert registry.get("calculator") is not None
        assert registry.get("get_datetime") is not None
        assert registry.get("read_file") is not None


# ---------------------------------------------------------------------------
# Orchestrator — direct_execute strategy
# ---------------------------------------------------------------------------

class TestOrchestratorDirectExecute:
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_direct_execute_strategy(self, MockRouterOpenAI, mock_planner_client):
        mock_router_client = MagicMock()
        MockRouterOpenAI.return_value = mock_router_client

        # Router returns direct_execute
        mock_router_client.chat.completions.create.return_value = _make_chat_response(
            json.dumps({
                "strategy": "direct_execute",
                "reasoning": "Simple formatting task",
            })
        )

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("Format this date")
        assert isinstance(result, OrchestratorResult)
        assert result.strategy == "direct_execute"
        assert result.steps_completed == 1
        assert result.results[0].routed_to == "executor"


# ---------------------------------------------------------------------------
# Orchestrator — analyze_only strategy
# ---------------------------------------------------------------------------

class TestOrchestratorAnalyzeOnly:
    @patch("agents.planner.client")
    @patch("agents.analyzer.client")
    @patch("agents.router.OpenAI")
    def test_analyze_only_strategy(self, MockRouterOpenAI, mock_anthropic_client, mock_planner_client):
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        # Router returns analyze_only
        mock_router.chat.completions.create.return_value = _make_chat_response(
            json.dumps({
                "strategy": "analyze_only",
                "reasoning": "Just analysis needed",
            })
        )

        # Anthropic returns analysis text
        text_block = SimpleNamespace(type="text", text="Thorough analysis of trade-offs")
        mock_anthropic_client.messages.create.return_value = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("What are the trade-offs of REST vs gRPC?")
        assert result.strategy == "analyze_only"
        assert result.steps_completed == 1
        assert result.results[0].routed_to == "analyzer"
        assert "Analysis complete" in result.results[0].result


# ---------------------------------------------------------------------------
# Orchestrator — plan_analyze_execute strategy
# ---------------------------------------------------------------------------

class TestOrchestratorPlanAnalyzeExecute:
    @patch("agents.analyzer.client")
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_plan_analyze_execute_strategy(
        self, MockRouterOpenAI, mock_planner_client, mock_anthropic_client
    ):
        # --- Router mock ---
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        # Strategy response
        strategy_resp = _make_chat_response(
            json.dumps({
                "strategy": "plan_analyze_execute",
                "reasoning": "Complex problem",
            })
        )

        # Step routing responses (route to analyzer)
        step_route_resp = _make_chat_response(
            json.dumps({
                "agent_name": "analyzer",
                "reasoning": "Needs analysis",
                "confidence": 0.85,
            })
        )

        mock_router.chat.completions.create.side_effect = [
            strategy_resp,  # route_problem
            step_route_resp,  # route_step for step 1
            step_route_resp,  # route_step for step 2
        ]

        # --- Planner mock ---
        planner_resp = _make_chat_response(
            json.dumps([
                {"step_number": 1, "description": "Analyze current system"},
                {"step_number": 2, "description": "Design solution"},
            ])
        )
        mock_planner_client.chat.completions.create.return_value = planner_resp

        # --- Analyzer mock ---
        text_block = SimpleNamespace(type="text", text="Analysis complete")
        mock_anthropic_client.messages.create.return_value = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("Design a microservices migration")
        assert result.strategy == "plan_analyze_execute"
        assert result.steps_completed == 2
        assert len(result.routing_decisions) == 2


# ---------------------------------------------------------------------------
# Orchestrator — unknown strategy falls back
# ---------------------------------------------------------------------------

class TestOrchestratorUnknownStrategy:
    @patch("agents.analyzer.client")
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_unknown_strategy_falls_back_to_full_pipeline(
        self, MockRouterOpenAI, mock_planner_client, mock_anthropic_client
    ):
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        # Return an unknown strategy
        strategy_resp = _make_chat_response(
            json.dumps({
                "strategy": "some_unknown_strategy",
                "reasoning": "Who knows",
            })
        )
        # Then route step to analyzer
        step_route_resp = _make_chat_response(
            json.dumps({
                "agent_name": "analyzer",
                "reasoning": "Needs analysis",
                "confidence": 0.85,
            })
        )
        mock_router.chat.completions.create.side_effect = [
            strategy_resp,
            step_route_resp,
        ]

        # Planner returns one step
        planner_resp = _make_chat_response(
            json.dumps([
                {"step_number": 1, "description": "Single step"},
            ])
        )
        mock_planner_client.chat.completions.create.return_value = planner_resp

        # Analyzer
        text_block = SimpleNamespace(type="text", text="Analyzed")
        mock_anthropic_client.messages.create.return_value = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("Something weird")
        # Should fall back to plan_analyze_execute
        assert result.strategy == "plan_analyze_execute"


# ---------------------------------------------------------------------------
# Orchestrator — routing to executor within plan_analyze_execute
# ---------------------------------------------------------------------------

class TestOrchestratorRouteToExecutor:
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_step_routed_to_executor(self, MockRouterOpenAI, mock_planner_client):
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        strategy_resp = _make_chat_response(
            json.dumps({
                "strategy": "plan_analyze_execute",
                "reasoning": "Needs planning",
            })
        )
        step_route_resp = _make_chat_response(
            json.dumps({
                "agent_name": "executor",
                "reasoning": "Simple step",
                "confidence": 0.95,
            })
        )
        mock_router.chat.completions.create.side_effect = [
            strategy_resp,
            step_route_resp,
        ]

        planner_resp = _make_chat_response(
            json.dumps([
                {"step_number": 1, "description": "Format the output"},
            ])
        )
        mock_planner_client.chat.completions.create.return_value = planner_resp

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("Format this output nicely")
        assert result.results[0].routed_to == "executor"
        assert "(skipped" in result.results[0].analysis


# ---------------------------------------------------------------------------
# Orchestrator — memory saving
# ---------------------------------------------------------------------------

class TestOrchestratorMemory:
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_saves_to_memory(self, MockRouterOpenAI, mock_planner_client):
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        mock_router.chat.completions.create.return_value = _make_chat_response(
            json.dumps({
                "strategy": "direct_execute",
                "reasoning": "Simple",
            })
        )

        from orchestrator import Orchestrator

        mem = _build_memory()
        assert mem.count() == 0

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=mem,
        )
        orch.run("Simple task")

        # At least the plan summary should have been saved
        assert mem.count() >= 1


# ---------------------------------------------------------------------------
# Orchestrator — routing to planner (sub-plan)
# ---------------------------------------------------------------------------

class TestOrchestratorRouteToPlannerSubPlan:
    @patch("agents.planner.client")
    @patch("agents.router.OpenAI")
    def test_step_routed_to_planner(self, MockRouterOpenAI, mock_planner_client):
        mock_router = MagicMock()
        MockRouterOpenAI.return_value = mock_router

        strategy_resp = _make_chat_response(
            json.dumps({
                "strategy": "plan_analyze_execute",
                "reasoning": "Complex",
            })
        )
        # Route the step to planner for sub-planning
        step_route_resp = _make_chat_response(
            json.dumps({
                "agent_name": "planner",
                "reasoning": "Needs further breakdown",
                "confidence": 0.8,
            })
        )
        mock_router.chat.completions.create.side_effect = [
            strategy_resp,
            step_route_resp,
        ]

        # First planner call: main plan
        main_plan_resp = _make_chat_response(
            json.dumps([
                {"step_number": 1, "description": "Break down infrastructure"},
            ])
        )
        # Second planner call: sub-plan
        sub_plan_resp = _make_chat_response(
            json.dumps([
                {"step_number": 1, "description": "Setup network"},
                {"step_number": 2, "description": "Deploy services"},
            ])
        )
        mock_planner_client.chat.completions.create.side_effect = [
            main_plan_resp,
            sub_plan_resp,
        ]

        from orchestrator import Orchestrator

        orch = Orchestrator(
            tool_registry=_build_tool_registry(),
            memory=_build_memory(),
        )

        result = orch.run("Design infrastructure")
        assert result.results[0].routed_to == "planner"
        assert "Sub-plan" in result.results[0].analysis
        assert "2 steps" in result.results[0].result
