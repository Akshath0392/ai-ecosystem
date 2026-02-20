# Personal AI Ecosystem

A multi-model AI orchestration framework that coordinates specialized agents to solve problems. It uses intelligent routing to choose the best strategy and agents for different task types, backed by persistent vector memory, tool calling, and full observability.

## Architecture

```
User Input (problem)
    |
    v
Orchestrator
    |
    v
Router (GPT-4.1-mini) --- decides strategy
    |
    +--> plan_analyze_execute (complex problems)
    |      Planner (GPT-4.1) -> steps
    |        For each step:
    |          Router -> picks best agent
    |          Analyzer (Claude) -> deep analysis
    |          Executor -> result
    |
    +--> analyze_only (analytical questions)
    |      Analyzer (Claude) -> direct analysis
    |
    +--> direct_execute (simple tasks)
           Executor -> immediate result
    |
    v
Memory (ChromaDB) --- saves results for future recall
    |
    v
Observability Dashboard --- traces, metrics, events
```

## Project Structure

```
ai_os/
├── main.py                    # Entry point
├── orchestrator.py            # Pipeline coordinator
├── schemas.py                 # Pydantic data models
├── config.py                  # Environment config
├── agents/
│   ├── base.py                # BaseAgent ABC (memory, tools, tracing)
│   ├── planner.py             # GPT-4.1 — breaks problems into steps
│   ├── analyzer.py            # Claude Opus — deep analysis & reasoning
│   ├── executor.py            # Lightweight task executor
│   ├── router.py              # GPT-4.1-mini — strategy & agent routing
│   └── registry.py            # AgentCard + AgentRegistry for discovery
├── tools/
│   ├── base.py                # BaseTool ABC (OpenAI + Anthropic schemas)
│   ├── registry.py            # ToolRegistry — execute & track tools
│   ├── calculator.py          # Safe math evaluation (AST-based)
│   ├── datetime_tool.py       # Current time & date arithmetic
│   └── file_reader.py         # Project file reader (path-traversal safe)
├── memory/
│   ├── base.py                # BaseMemory ABC
│   └── store.py               # ChromaDB vector store (persistent)
└── observability/
    ├── tracer.py              # Distributed-style trace spans
    ├── metrics.py             # Counters, durations, gauges
    ├── events.py              # Pub/sub event bus
    └── dashboard.py           # Formatted dashboard output
```

## Getting Started

### Prerequisites

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys) (for the Planner and Router agents)
- An [Anthropic API key](https://console.anthropic.com/settings/keys) (for the Analyzer agent)

### 1. Clone and navigate to the project

```bash
git clone <your-repo-url>
cd ai-ecosystem
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `openai`, `anthropic`, `pydantic`, and `chromadb`. ChromaDB brings in ONNX Runtime for local embeddings — no extra setup needed.

### 4. Set your API keys

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

Or create a `.env` file in the project root (not committed to git):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

### 5. Run the demo

```bash
cd ai_os
python main.py
```

The demo runs three problems back-to-back to showcase the different routing strategies:

1. **Complex problem** — *"Design a microservices migration strategy for our monolith"*
   - Router picks `plan_analyze_execute`
   - Planner breaks it into steps, Router picks an agent per step, Analyzer reasons deeply, Executor confirms
2. **Analytical question** — *"What are the trade-offs between REST and gRPC for internal APIs?"*
   - Router picks `analyze_only`
   - Sent directly to the Analyzer, skipping planning
3. **Simple task** — *"Format the date 2025-01-15 as January 15, 2025"*
   - Router picks `direct_execute`
   - Executor handles it immediately with no LLM calls

After all three, the full observability dashboard is printed (trace tree, metrics, event timeline).

### First-run note

On the very first run, ChromaDB downloads a ~79MB embedding model (`all-MiniLM-L6-v2` via ONNX) to `~/.cache/chroma/`. This is a one-time download and is reused on all subsequent runs.

### 6. Run with your own problem

Edit `main.py` or use the orchestrator directly in a script or REPL:

```python
cd ai_os
python
```

```python
>>> import logging
>>> logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)-18s | %(message)s", datefmt="%H:%M:%S")
>>>
>>> from orchestrator import Orchestrator
>>> ai = Orchestrator()
>>> result = ai.run("Plan a database migration from MySQL to PostgreSQL")
>>>
>>> print(result.strategy)
'plan_analyze_execute'
>>> print(result.steps_completed)
5
>>> for r in result.results:
...     print(f"  Step {r.step.step_number}: {r.step.description}")
...     print(f"    -> {r.routed_to}")
```

### 7. Reset memory

Memory persists between runs in `ai_os/memory/chroma_db/`. To start fresh:

```bash
rm -rf ai_os/memory/chroma_db
```

### 8. View the observability dashboard

The dashboard is printed automatically at the end of `main.py`. To print it manually in your own code:

```python
from observability import print_dashboard
print_dashboard()
```

### Troubleshooting

| Issue | Fix |
|-------|-----|
| `openai.OpenAIError: The api_key client option must be set` | Export `OPENAI_API_KEY` in your shell |
| `anthropic.AuthenticationError` | Export `ANTHROPIC_API_KEY` in your shell |
| `ModuleNotFoundError: No module named 'chromadb'` | Run `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'agents'` | Make sure you `cd ai_os` before running `python main.py` |
| Slow first run (~60-90s extra) | ChromaDB is downloading the embedding model — one-time only |
| Want to change the default problem | Edit the `ai.run(...)` calls in `main.py` |

## Components

### Agents

| Agent | Model | Role | Cost |
|-------|-------|------|------|
| **Planner** | GPT-4.1 | Breaks problems into step-by-step plans | Medium |
| **Analyzer** | Claude Opus | Deep analysis and reasoning | High |
| **Executor** | None (local) | Executes tasks directly | Low |
| **Router** | GPT-4.1-mini | Classifies problems and routes to best agent | Low |

Each agent extends `BaseAgent`, which provides:
- **Memory recall** — semantic search for relevant context from past runs
- **Tool calling** — multi-round tool use loops (OpenAI and Anthropic formats)
- **Observability** — automatic tracing, metrics, and event emission

### Routing Intelligence

The Router makes two types of decisions:

**Problem-level** — classifies the overall strategy:
- `plan_analyze_execute` — complex, multi-step problems
- `analyze_only` — questions, evaluations, trade-off analysis
- `direct_execute` — simple, mechanical tasks

**Step-level** — for each step in a plan, picks the best agent based on capabilities and cost.

### Tools

Tools are available to agents during their LLM calls. Each tool auto-generates schemas for both OpenAI and Anthropic APIs.

| Tool | Description |
|------|-------------|
| `calculator` | Safe math evaluation (`2 + 3 * 4`, `2 ** 10`) using AST parsing |
| `get_datetime` | Current UTC time or days-until-date calculation |
| `read_file` | Read project files (5KB cap, path traversal protection) |

Add custom tools by extending `BaseTool`:

```python
from tools.base import BaseTool

class MyTool(BaseTool):
    name = "my_tool"
    description = "Does something useful"
    parameters = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "The input"}
        },
        "required": ["input"],
    }

    def execute(self, input: str) -> str:
        return f"Result: {input}"
```

### Memory

ChromaDB-backed vector store with persistent storage. Memory survives between runs.

- **Write** — the orchestrator saves plans and analyses after each run
- **Recall** — agents search memory before each LLM call and inject relevant context into prompts
- **Embeddings** — `all-MiniLM-L6-v2` (ONNX, local, no API calls)
- **Similarity** — cosine distance for semantic search

Data is stored at `ai_os/memory/chroma_db/`.

### Observability

Three pillars, all integrated via global singletons:

**Tracing** — nested span tree for every pipeline run:
```
[+] pipeline (12450.3ms) [problem=Design a microservices..., strategy=plan_analyze_execute]
  [+] router.route_problem (340.2ms) [strategy=plan_analyze_execute]
  [+] agent.planner (2100.5ms) [agent=planner, duration_s=2.1]
  [+] router.route_step.1 (280.1ms) [agent=analyzer, confidence=0.95]
  [+] agent.analyzer (4500.8ms) [agent=analyzer, duration_s=4.5]
  [+] agent.executor (1.2ms) [agent=executor, duration_s=0.001]
```

**Metrics** — counters, durations, and gauges:
```
COUNTERS
  agent.analyzer.calls                            3
  agent.planner.calls                             1
  pipeline.strategy.plan_analyze_execute          1

DURATIONS
  name                                      count    total      avg      min      max
  agent.analyzer.duration                       3   12.30s    4.10s    3.20s    5.10s
  pipeline.total_duration                       1   18.50s   18.50s   18.50s   18.50s

GAUGES
  memory.entries                               12.0
```

**Events** — pub/sub bus with full timeline:
```
  +  0.00s  pipeline_start                 problem=Design a microservices...
  +  0.34s  routing_decision               type=strategy, strategy=plan_analyze_execute
  +  0.35s  agent_start                    agent=planner
  +  2.45s  agent_end                      agent=planner, status=ok, duration_s=2.1
  + 18.50s  pipeline_end                   strategy=plan_analyze_execute, steps=5
```

Subscribe to events programmatically:

```python
from observability import events

events.subscribe("agent_end", lambda e: print(f"Agent {e.data['agent']} finished"))
events.subscribe("*", lambda e: log_to_file(e))  # wildcard
```

## Data Models

All data flows through typed Pydantic models defined in `schemas.py`:

| Model | Purpose |
|-------|---------|
| `PlanStep` | Single step (`step_number`, `description`) |
| `PlannerOutput` | Full plan from planner |
| `ToolCall` | Record of a tool invocation |
| `MemoryEntry` | Stored memory with relevance score |
| `RoutingDecision` | Agent selection (`agent_name`, `reasoning`, `confidence`) |
| `RoutingPlan` | Strategy decision for a problem |
| `AnalysisResult` | Analyzer output with tool calls |
| `ExecutionResult` | Final result per step (includes `routed_to`) |
| `OrchestratorResult` | Complete pipeline output |

## Programmatic Usage

```python
from orchestrator import Orchestrator

ai = Orchestrator()
result = ai.run("Design a caching strategy for our API")

print(result.strategy)          # "plan_analyze_execute"
print(result.steps_completed)   # 5
print(result.memories_recalled) # 3

for r in result.results:
    print(f"Step {r.step.step_number}: {r.step.description}")
    print(f"  Routed to: {r.routed_to}")
    print(f"  Analysis: {r.analysis[:200]}")
```

Access observability data:

```python
from observability import tracer, metrics, events, print_dashboard

# Print full dashboard
print_dashboard()

# Query metrics
print(metrics.get_counter("agent.analyzer.calls"))
print(metrics.get_duration_stats("pipeline.total_duration"))

# Query event history
for e in events.history("routing_decision"):
    print(e.data)

# Get trace tree
for trace in tracer.all_traces():
    print(tracer.format_trace_tree(trace))
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | GPT-4.1 (planner) and GPT-4.1-mini (router) |
| `anthropic` | Claude Opus (analyzer) |
| `pydantic` | Data validation and schemas |
| `chromadb` | Vector memory with local ONNX embeddings |
