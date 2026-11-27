"""Aggregate closed-loop results and per-control-step costs."""


def summarize(episodes: list[dict]) -> dict:
    count = len(episodes)
    steps = sum(row["steps"] for row in episodes)
    successes = sum(row["success"] for row in episodes)
    return {
        "episodes": count,
        "successes": successes,
        "success_rate": successes / count,
        "mean_return": sum(row["reward"] for row in episodes) / count,
        "mean_steps": steps / count,
        "mean_nodes": sum(row["nodes"] for row in episodes) / steps,
        "mean_edges": sum(row["edges"] for row in episodes) / steps,
        "empty_graphs": sum(row["empty_graphs"] for row in episodes),
        "graph_ms_per_step": 1000 * sum(row["graph_seconds"] for row in episodes) / steps,
        "model_ms_per_step": 1000 * sum(row["model_seconds"] for row in episodes) / steps,
    }
