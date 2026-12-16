from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agents.base import BaseAgent

logger = logging.getLogger("agent.registry")


@dataclass
class AgentCard:
    name: str
    description: str
    capabilities: list[str]
    agent: BaseAgent
    cost: str = "low"  # low, medium, high — helps router make cost-aware decisions


class AgentRegistry:
    def __init__(self):
        self._agents: dict[str, AgentCard] = {}

    def register(self, card: AgentCard):
        self._agents[card.name] = card
        logger.info(
            "Registered agent: %s (%s)", card.name, ", ".join(card.capabilities)
        )

    def get(self, name: str) -> AgentCard | None:
        return self._agents.get(name)

    def all_cards(self) -> list[AgentCard]:
        return list(self._agents.values())

    def names(self) -> list[str]:
        return list(self._agents.keys())

    def describe_for_llm(self) -> str:
        """Format agent info for inclusion in an LLM prompt."""
        lines = []
        for card in self._agents.values():
            caps = ", ".join(card.capabilities)
            lines.append(
                f"- name: {card.name}\n"
                f"  description: {card.description}\n"
                f"  capabilities: [{caps}]\n"
                f"  cost: {card.cost}"
            )
        return "\n".join(lines)
