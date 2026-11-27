"""Run one fixed-hole episode with a reset streaming policy."""
from src.envs.maniskill.adapter import PandaBenchmark, scalar
from src.policies.streaming import StreamingPolicy


def rollout(env, benchmark: PandaBenchmark, policy: StreamingPolicy, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    policy.reset()
    success = terminated = truncated = False
    reward_sum = graph_seconds = model_seconds = 0.0
    nodes = edges = empty_graphs = 0
    for step in range(1, benchmark.config.horizon + 1):
        result = policy.act(benchmark.observe(observation))
        nodes += result.nodes
        edges += result.edges
        empty_graphs += result.nodes == 0
        graph_seconds += result.graph_seconds
        model_seconds += result.model_seconds
        observation, reward, term, trunc, info = env.step(benchmark.action(env, result.action))
        reward_sum += float(scalar(reward))
        success = bool(scalar(info["success"]))
        terminated, truncated = bool(scalar(term)), bool(scalar(trunc))
        if success or terminated or truncated:
            break

    return {
        "seed": seed,
        "steps": step,
        "success": success,
        "terminated": terminated,
        "truncated": truncated,
        "reward": reward_sum,
        "nodes": nodes,
        "edges": edges,
        "empty_graphs": empty_graphs,
        "graph_seconds": graph_seconds,
        "model_seconds": model_seconds,
    }
