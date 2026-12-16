"""Tests for ai_os/agents/ — base, router, analyzer, planner, executor, registry."""

import json
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from agents.base import BaseAgent
from agents.executor import ExecutorAgent
from agents.registry import AgentCard, AgentRegistry
from memory.store import MemoryStore
from schemas import AnalysisResult, ExecutionResult, PlanStep, ToolCall
from tools.calculator import CalculatorTool
from tools.registry import ToolRegistry


# ===================================================================
# BaseAgent
# ===================================================================

class ConcreteAgent(BaseAgent):
    """Minimal concrete implementation so we can test BaseAgent behaviour."""

    def run(self, input_text, context=None):
        return f"processed: {input_text}"


class TestBaseAgent:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent("test_agent")

    def test_concrete_agent_has_name(self):
        agent = ConcreteAgent("my_agent")
        assert agent.name == "my_agent"

    def test_concrete_agent_run(self):
        agent = ConcreteAgent("a")
        assert agent.run("hello") == "processed: hello"

    def test_recall_no_memory(self):
        agent = ConcreteAgent("a")
        assert agent.recall("anything") == ""

    def test_recall_empty_results(self):
        mem = MemoryStore(persist_dir=None, collection_name="test_recall_empty")
        agent = ConcreteAgent("a", memory=mem)
        # Empty store returns no results
        assert agent.recall("query") == ""

    def test_recall_with_results(self):
        mem = MemoryStore(persist_dir=None, collection_name="test_recall_results")
        mem.add("Previous analysis of microservices", {"type": "analysis"})
        agent = ConcreteAgent("a", memory=mem)
        result = agent.recall("microservices")
        assert "Relevant context" in result
        assert "microservices" in result

    def test_timed_run_success(self):
        agent = ConcreteAgent("a")
        result = agent._timed_run(lambda: "ok")
        assert result == "ok"

    def test_timed_run_exception_propagates(self):
        agent = ConcreteAgent("a")

        def failing():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            agent._timed_run(failing)


# ===================================================================
# ExecutorAgent
# ===================================================================

class TestExecutorAgent:
    def setup_method(self):
        self.executor = ExecutorAgent("executor")

    def test_run_produces_execution_result(self):
        step = PlanStep(step_number=1, description="Format data")
        analysis = AnalysisResult(
            step=step,
            analysis="The data needs JSON formatting",
            tool_calls=[],
        )
        result = self.executor.run(analysis)
        assert isinstance(result, ExecutionResult)
        assert result.step == step
        assert result.analysis == "The data needs JSON formatting"
        assert "Executed" in result.result
        assert "Format data" in result.result

    def test_run_preserves_tool_calls(self):
        step = PlanStep(step_number=1, description="Compute sum")
        tc = ToolCall(tool_name="calculator", arguments={"expression": "2+2"}, result="4")
        analysis = AnalysisResult(
            step=step,
            analysis="Need to compute",
            tool_calls=[tc],
        )
        result = self.executor.run(analysis)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].tool_name == "calculator"


# ===================================================================
# AgentRegistry
# ===================================================================

class TestAgentRegistry:
    def setup_method(self):
        self.registry = AgentRegistry()
        self.agent = ConcreteAgent("test_agent")
        self.card = AgentCard(
            name="test_agent",
            description="A test agent",
            capabilities=["testing", "mocking"],
            agent=self.agent,
            cost="low",
        )

    def test_register_and_get(self):
        self.registry.register(self.card)
        retrieved = self.registry.get("test_agent")
        assert retrieved is self.card

    def test_get_nonexistent_returns_none(self):
        assert self.registry.get("nope") is None

    def test_all_cards(self):
        self.registry.register(self.card)
        cards = self.registry.all_cards()
        assert len(cards) == 1
        assert cards[0].name == "test_agent"

    def test_names(self):
        self.registry.register(self.card)
        assert self.registry.names() == ["test_agent"]

    def test_describe_for_llm(self):
        self.registry.register(self.card)
        desc = self.registry.describe_for_llm()
        assert "test_agent" in desc
        assert "testing" in desc
        assert "low" in desc

    def test_multiple_agents(self):
        agent2 = ConcreteAgent("other_agent")
        card2 = AgentCard(
            name="other_agent",
            description="Another agent",
            capabilities=["other"],
            agent=agent2,
        )
        self.registry.register(self.card)
        self.registry.register(card2)
        assert len(self.registry.names()) == 2

    def test_overwrite_registration(self):
        self.registry.register(self.card)
        new_card = AgentCard(
            name="test_agent",
            description="Updated",
            capabilities=["new"],
            agent=self.agent,
        )
        self.registry.register(new_card)
        assert self.registry.get("test_agent").description == "Updated"


# ===================================================================
# RouterAgent (mocked LLM calls)
# ===================================================================

class TestRouterAgent:
    def _make_chat_response(self, content):
        """Build a mock OpenAI chat completion response."""
        message = SimpleNamespace(content=content, tool_calls=None)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])

    @patch("agents.router.OpenAI")
    def test_route_problem_plan_analyze_execute(self, MockOpenAI):
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_chat_response(
            json.dumps({
                "strategy": "plan_analyze_execute",
                "reasoning": "Complex problem needing breakdown",
            })
        )

        from agents.router import RouterAgent

        router = RouterAgent("agent descriptions here")
        plan = router.route_problem("Design a migration strategy")
        assert plan.strategy == "plan_analyze_execute"
        assert "Complex" in plan.reasoning

    @patch("agents.router.OpenAI")
    def test_route_problem_analyze_only(self, MockOpenAI):
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_chat_response(
            json.dumps({
                "strategy": "analyze_only",
                "reasoning": "Just needs analysis",
            })
        )

        from agents.router import RouterAgent

        router = RouterAgent("agents info")
        plan = router.route_problem("What are the trade-offs?")
        assert plan.strategy == "analyze_only"

    @patch("agents.router.OpenAI")
    def test_route_problem_direct_execute(self, MockOpenAI):
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_chat_response(
            json.dumps({
                "strategy": "direct_execute",
                "reasoning": "Simple task",
            })
        )

        from agents.router import RouterAgent

        router = RouterAgent("agents info")
        plan = router.route_problem("Format this date")
        assert plan.strategy == "direct_execute"

    @patch("agents.router.OpenAI")
    def test_route_step(self, MockOpenAI):
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._make_chat_response(
            json.dumps({
                "agent_name": "analyzer",
                "reasoning": "Needs deep analysis",
                "confidence": 0.9,
            })
        )

        from agents.router import RouterAgent

        router = RouterAgent("agents info")
        step = PlanStep(step_number=1, description="Analyze the system")
        decision = router.route_step(step)
        assert decision.agent_name == "analyzer"
        assert decision.confidence == 0.9


# ===================================================================
# PlannerAgent (mocked LLM calls)
# ===================================================================

class TestPlannerAgent:
    def _make_chat_response(self, content, tool_calls=None):
        message = SimpleNamespace(content=content, tool_calls=tool_calls)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])

    @patch("agents.planner.client")
    def test_run_returns_planner_output(self, mock_client):
        steps_json = json.dumps([
            {"step_number": 1, "description": "Research the problem"},
            {"step_number": 2, "description": "Design the solution"},
            {"step_number": 3, "description": "Implement the design"},
        ])
        mock_client.chat.completions.create.return_value = self._make_chat_response(steps_json)

        from agents.planner import PlannerAgent

        planner = PlannerAgent("planner", ToolRegistry(), MemoryStore(persist_dir=None, collection_name="test_planner"))
        output = planner.run("Build a REST API")
        assert output.problem == "Build a REST API"
        assert len(output.steps) == 3
        assert output.steps[0].description == "Research the problem"

    @patch("agents.planner.client")
    def test_run_empty_steps(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_chat_response("[]")

        from agents.planner import PlannerAgent

        planner = PlannerAgent("planner", ToolRegistry(), MemoryStore(persist_dir=None, collection_name="test_planner2"))
        output = planner.run("Nothing to do")
        assert output.steps == []

    @patch("agents.planner.client")
    def test_run_with_tool_calls(self, mock_client):
        # First response has tool calls
        tool_call = SimpleNamespace(
            id="tc_1",
            function=SimpleNamespace(
                name="calculator",
                arguments='{"expression": "365 * 2"}',
            ),
        )
        first_response = self._make_chat_response("", tool_calls=[tool_call])

        # Second response has the final answer
        steps_json = json.dumps([
            {"step_number": 1, "description": "Result is 730 days"},
        ])
        second_response = self._make_chat_response(steps_json, tool_calls=None)

        mock_client.chat.completions.create.side_effect = [first_response, second_response]

        from agents.planner import PlannerAgent

        registry = ToolRegistry()
        registry.register(CalculatorTool())
        planner = PlannerAgent("planner", registry, MemoryStore(persist_dir=None, collection_name="test_planner3"))
        output = planner.run("How many days in 2 years?")
        assert len(output.steps) == 1


# ===================================================================
# AnalyzerAgent (mocked LLM calls)
# ===================================================================

class TestAnalyzerAgent:
    @patch("agents.analyzer.client")
    def test_run_returns_analysis_result(self, mock_anthropic_client):
        text_block = SimpleNamespace(type="text", text="Deep analysis of the system")
        response = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )
        mock_anthropic_client.messages.create.return_value = response

        from agents.analyzer import AnalyzerAgent

        analyzer = AnalyzerAgent(
            "analyzer",
            ToolRegistry(),
            MemoryStore(persist_dir=None, collection_name="test_analyzer"),
        )
        step = PlanStep(step_number=1, description="Analyze system architecture")
        result = analyzer.run(step)
        assert isinstance(result, AnalysisResult)
        assert result.analysis == "Deep analysis of the system"
        assert result.tool_calls == []

    @patch("agents.analyzer.client")
    def test_run_with_tool_use(self, mock_anthropic_client):
        # First response: tool_use
        tool_block = SimpleNamespace(
            type="tool_use",
            id="tool_1",
            name="calculator",
            input={"expression": "100 / 4"},
        )
        first_response = SimpleNamespace(
            content=[tool_block],
            stop_reason="tool_use",
        )

        # Second response: final text
        text_block = SimpleNamespace(type="text", text="The result is 25")
        second_response = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )
        mock_anthropic_client.messages.create.side_effect = [first_response, second_response]

        from agents.analyzer import AnalyzerAgent

        registry = ToolRegistry()
        registry.register(CalculatorTool())
        analyzer = AnalyzerAgent(
            "analyzer",
            registry,
            MemoryStore(persist_dir=None, collection_name="test_analyzer2"),
        )
        step = PlanStep(step_number=1, description="Compute 100 / 4")
        result = analyzer.run(step)
        assert "25" in result.analysis
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].tool_name == "calculator"
        assert result.tool_calls[0].result == "25.0"

    @patch("agents.analyzer.client")
    def test_run_no_tool_registry(self, mock_anthropic_client):
        text_block = SimpleNamespace(type="text", text="Analysis without tools")
        response = SimpleNamespace(
            content=[text_block],
            stop_reason="end_turn",
        )
        mock_anthropic_client.messages.create.return_value = response

        from agents.analyzer import AnalyzerAgent

        analyzer = AnalyzerAgent("analyzer")
        step = PlanStep(step_number=1, description="Think about this")
        result = analyzer.run(step)
        assert result.analysis == "Analysis without tools"
