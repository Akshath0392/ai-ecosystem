from __future__ import annotations

from pydantic import BaseModel


class PlanStep(BaseModel):
    step_number: int
    description: str


class PlannerOutput(BaseModel):
    problem: str
    steps: list[PlanStep]


class ToolCall(BaseModel):
    tool_name: str
    arguments: dict
    result: str


class MemoryEntry(BaseModel):
    id: str
    content: str
    metadata: dict
    score: float = 0.0


class RoutingDecision(BaseModel):
    agent_name: str
    reasoning: str
    confidence: float


class RoutingPlan(BaseModel):
    strategy: str  # "plan_analyze_execute", "analyze_only", "direct_execute"
    reasoning: str
    step_routes: list[RoutingDecision] = []


class AnalysisResult(BaseModel):
    step: PlanStep
    analysis: str
    tool_calls: list[ToolCall] = []


class ExecutionResult(BaseModel):
    step: PlanStep
    analysis: str
    result: str
    tool_calls: list[ToolCall] = []
    routed_to: str = ""


class OrchestratorResult(BaseModel):
    problem: str
    strategy: str
    steps_completed: int
    total_tool_calls: int
    memories_recalled: int
    routing_decisions: list[RoutingDecision]
    results: list[ExecutionResult]
