import json
import logging

from openai import OpenAI

from observability.tracer import tracer
from observability.metrics import metrics
from observability.events import events
from schemas import PlanStep, RoutingDecision, RoutingPlan

logger = logging.getLogger("agent.router")

STRATEGY_PROMPT = """\
You are a routing agent. Given a problem and available agents, decide the best strategy.

Available agents:
{agents}

Strategies:
- "plan_analyze_execute": Complex problems needing breakdown into steps, analysis, then execution.
- "analyze_only": Problems that just need deep analysis without planning or execution.
- "direct_execute": Simple tasks that can be executed immediately without planning or analysis.

Problem:
{problem}

Return JSON:
{{
  "strategy": "<strategy_name>",
  "reasoning": "<why this strategy>"
}}
"""

STEP_ROUTE_PROMPT = """\
You are a routing agent. Given a task step and available agents, pick the best agent.

Available agents:
{agents}

Task step:
  Step {step_number}: {description}

Pick the single best agent for this step. Consider capabilities and cost.

Return JSON:
{{
  "agent_name": "<agent_name>",
  "reasoning": "<why this agent>",
  "confidence": <0.0 to 1.0>
}}
"""


class RouterAgent:
    def __init__(self, agents_description: str):
        self.agents_description = agents_description
        self.client = OpenAI()

    def route_problem(self, problem: str) -> RoutingPlan:
        """Decide the overall pipeline strategy for a problem."""
        logger.info("Routing problem: %s", problem[:80])

        span = tracer.start_span("router.route_problem", metadata={"problem": problem[:80]})
        metrics.increment("router.route_problem.calls")

        prompt = STRATEGY_PROMPT.format(
            agents=self.agents_description, problem=problem
        )

        with metrics.timer("router.route_problem.duration"):
            response = self.client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
            )

        raw = response.choices[0].message.content
        logger.debug("Router raw response: %s", raw)

        parsed = json.loads(raw)
        plan = RoutingPlan(
            strategy=parsed["strategy"],
            reasoning=parsed["reasoning"],
        )

        events.emit("routing_decision", {
            "type": "strategy",
            "strategy": plan.strategy,
            "reasoning": plan.reasoning,
        })
        tracer.end_span(span, status="ok", metadata={"strategy": plan.strategy})

        logger.info("Strategy: %s — %s", plan.strategy, plan.reasoning)
        return plan

    def route_step(self, step: PlanStep) -> RoutingDecision:
        """Pick the best agent for a specific step."""
        logger.info("Routing step %d: %s", step.step_number, step.description[:60])

        span = tracer.start_span(
            f"router.route_step.{step.step_number}",
            metadata={"step": step.step_number},
        )
        metrics.increment("router.route_step.calls")

        prompt = STEP_ROUTE_PROMPT.format(
            agents=self.agents_description,
            step_number=step.step_number,
            description=step.description,
        )

        with metrics.timer("router.route_step.duration"):
            response = self.client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
            )

        raw = response.choices[0].message.content
        parsed = json.loads(raw)
        decision = RoutingDecision(**parsed)

        events.emit("routing_decision", {
            "type": "step",
            "step": step.step_number,
            "agent": decision.agent_name,
            "confidence": decision.confidence,
        })
        tracer.end_span(span, status="ok", metadata={
            "agent": decision.agent_name,
            "confidence": decision.confidence,
        })

        logger.info(
            "Step %d -> %s (%.0f%% confidence): %s",
            step.step_number,
            decision.agent_name,
            decision.confidence * 100,
            decision.reasoning,
        )
        return decision
