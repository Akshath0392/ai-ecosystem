from observability.tracer import tracer
from observability.metrics import metrics
from observability.events import events


def print_trace_tree():
    """Print the trace tree for the most recent trace."""
    traces = tracer.all_traces()
    if not traces:
        print("(no traces recorded)")
        return

    for trace in traces:
        print(tracer.format_trace_tree(trace))
        print()


def print_dashboard():
    """Print the full observability dashboard."""
    width = 64

    print(f"\n{'=' * width}")
    print(" OBSERVABILITY DASHBOARD")
    print(f"{'=' * width}")

    # Trace tree
    print(f"\n--- TRACE TREE ---")
    print_trace_tree()

    # Metrics
    summary = metrics.format_summary()
    if summary:
        print(f"--- METRICS ---")
        print(summary)

    # Event timeline
    event_counts = events.event_counts()
    if event_counts:
        print(f"\n--- EVENT SUMMARY ---")
        for etype, count in sorted(event_counts.items()):
            print(f"  {etype:<40} {count:>4}x")

    # Event timeline (last 20)
    history = events.history()
    if history:
        t0 = history[0].timestamp
        print(f"\n--- EVENT TIMELINE (last 20) ---")
        for e in history[-20:]:
            offset = e.timestamp - t0
            summary_parts = []
            for k, v in e.data.items():
                val = str(v)
                if len(val) > 40:
                    val = val[:37] + "..."
                summary_parts.append(f"{k}={val}")
            detail = ", ".join(summary_parts) if summary_parts else ""
            print(f"  +{offset:>7.2f}s  {e.event_type:<30} {detail}")

    print(f"\n{'=' * width}")
