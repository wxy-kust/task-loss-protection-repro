#!/usr/bin/env python3
"""Reproducible, fully synthetic experiments for Paper 2.

The model represents an abstract B0-class point-to-point UAV mission using
synthetic service-function nodes F01...Fn. It does not encode any real
aircraft, region, regulation, provider, or operational dataset.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


MASTER_SEED = 20261119
FAMILIES = ("serial", "hub", "distributed", "modular", "random_dag", "preferential_dag")
FAMILY_LABELS = {
    "serial": "串联依赖",
    "hub": "共享枢纽",
    "distributed": "分散多源",
    "modular": "模块化依赖",
    "random_dag": "随机分层DAG",
    "preferential_dag": "优先连接分层DAG",
}
NETWORK_SIZES = (16, 32)
REPLICATES = 20
TASK_COUNT = 6
FAILURE_GROUP_SIZES = (1, 2, 3)
PROTECTION_BUDGETS = (1, 2, 3)
PROTECTION_EFFECTIVENESS = (0.5, 1.0)
RANDOM_DEFENSE_DRAWS = 30


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mask_from(nodes) -> int:
    out = 0
    for node in nodes:
        out |= 1 << node
    return out


def bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def make_network(family: str, n: int, replicate: int) -> dict[str, Any]:
    seed = MASTER_SEED + (FAMILIES.index(family) + 1) * 100_000 + n * 100 + replicate
    rng = random.Random(seed)
    layer_size = n // 4
    layers = [list(range(layer * layer_size, (layer + 1) * layer_size)) for layer in range(4)]
    module_count = 4
    children = [0] * n
    parents = [0] * n
    out_degree = [0] * n
    edges: set[tuple[int, int]] = set()

    def add_edge(u: int, v: int) -> None:
        if u != v and (u, v) not in edges:
            edges.add((u, v))
            out_degree[u] += 1

    hub_nodes: dict[int, list[int]] = {}
    if family == "hub":
        for layer in range(3):
            count = max(1, min(2, len(layers[layer])))
            hub_nodes[layer] = rng.sample(layers[layer], count)

    for layer in range(1, 4):
        previous = layers[layer - 1]
        older = layers[layer - 2] if layer >= 2 else []
        for position, v in enumerate(layers[layer]):
            if family == "serial":
                chosen = [rng.choice(previous)]
                if len(previous) > 1 and rng.random() < 0.25:
                    extra = rng.choice([u for u in previous if u not in chosen])
                    chosen.append(extra)
            elif family == "hub":
                chosen = [rng.choice(hub_nodes[layer - 1])]
                if len(previous) > 1 and rng.random() < 0.35:
                    options = [u for u in previous if u not in chosen]
                    chosen.append(rng.choice(options))
            elif family == "distributed":
                degree = min(len(previous), 2 if len(previous) < 8 else 3)
                chosen = rng.sample(previous, degree)
                if older and rng.random() < 0.20:
                    chosen.append(rng.choice(older))
            elif family == "modular":
                target_module = position % module_count
                same_module = [u for j, u in enumerate(previous) if j % module_count == target_module]
                chosen = [rng.choice(same_module or previous)]
                if len(previous) > 1 and rng.random() < 0.35:
                    if rng.random() < 0.80 and len(same_module) > 1:
                        options = [u for u in same_module if u not in chosen]
                    else:
                        options = [u for u in previous if u not in chosen]
                    if options:
                        chosen.append(rng.choice(options))
            elif family == "random_dag":
                # Independent Bernoulli arcs over all earlier layers. The
                # expected number of upstream parents is approximately two;
                # a fallback edge prevents isolated downstream functions.
                upstream = [u for earlier in layers[:layer] for u in earlier]
                probability = min(1.0, 2.0 / len(upstream))
                chosen = [u for u in upstream if rng.random() < probability]
                if not chosen:
                    chosen = [rng.choice(upstream)]
            elif family == "preferential_dag":
                # A fixed-layer, feed-forward adaptation of cumulative
                # advantage: each node selects two parents among all earlier
                # layers, with probability proportional to parent out-degree+1.
                upstream = [u for earlier in layers[:layer] for u in earlier]
                chosen = []
                remaining = upstream.copy()
                for _ in range(min(2, len(remaining))):
                    weights = [out_degree[u] + 1 for u in remaining]
                    parent = rng.choices(remaining, weights=weights, k=1)[0]
                    chosen.append(parent)
                    remaining.remove(parent)
            else:
                raise ValueError(f"Unknown family: {family}")
            for u in chosen:
                add_edge(u, v)

    for u, v in edges:
        children[u] |= 1 << v
        parents[v] |= 1 << u

    overlap = "high" if replicate % 2 else "low"
    # High-overlap profiles draw more often from shared hot pools, but no one
    # function is mandatory for every task. This avoids making one failure
    # automatically erase the entire task catalogue by construction.
    hot_pools = {
        layer_idx: rng.sample(layer_nodes, max(1, len(layer_nodes) // 2))
        for layer_idx, layer_nodes in enumerate(layers)
    } if overlap == "high" else {i: [] for i in range(4)}
    tasks: list[int] = []
    for _ in range(TASK_COUNT):
        required = set()
        for layer_idx, layer_nodes in enumerate(layers):
            if overlap == "high" and rng.random() < 0.65:
                required.add(rng.choice(hot_pools[layer_idx]))
            else:
                required.add(rng.choice(layer_nodes))
        tasks.append(mask_from(required))
    hot_nodes = sorted({node for pool in hot_pools.values() for node in pool})

    return {
        "family": family,
        "family_label": FAMILY_LABELS[family],
        "n": n,
        "replicate": replicate,
        "seed": seed,
        "network_id": f"{family.upper()}_N{n}_R{replicate:02d}",
        "layers": layers,
        "children": children,
        "parents": parents,
        "edges": sorted(edges),
        "tasks": tasks,
        "task_overlap": "高" if overlap == "high" else "低",
        "hot_nodes": hot_nodes,
    }


def make_loss_function(net: dict[str, Any]):
    children = net["children"]
    tasks = net["tasks"]
    n_tasks = len(tasks)
    cache: dict[int, float] = {0: 0.0}

    def loss(seed_mask: int) -> float:
        if seed_mask in cache:
            return cache[seed_mask]
        failed = seed_mask
        frontier = seed_mask
        while frontier:
            newly_failed = 0
            for node in bits(frontier):
                newly_failed |= children[node]
            newly_failed &= ~failed
            if not newly_failed:
                break
            failed |= newly_failed
            frontier = newly_failed
        # Primary outcome: equal-weight average share of required service
        # functions unavailable within each synthetic mission profile. This is
        # a capacity-loss proxy, not a binary task success/failure probability.
        result = mean(
            (task_mask & failed).bit_count() / task_mask.bit_count()
            for task_mask in tasks
        )
        cache[seed_mask] = result
        return result

    return loss


def degree_scores(net: dict[str, Any]) -> list[float]:
    return [net["parents"][i].bit_count() + net["children"][i].bit_count() for i in range(net["n"])]


def directed_betweenness(net: dict[str, Any]) -> list[float]:
    n = net["n"]
    adjacency = [[] for _ in range(n)]
    for u, v in net["edges"]:
        adjacency[u].append(v)
    centrality = [0.0] * n
    for source in range(n):
        stack: list[int] = []
        predecessors = [[] for _ in range(n)]
        sigma = [0.0] * n
        sigma[source] = 1.0
        distance = [-1] * n
        distance[source] = 0
        queue = deque([source])
        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in adjacency[v]:
                if distance[w] < 0:
                    distance[w] = distance[v] + 1
                    queue.append(w)
                if distance[w] == distance[v] + 1:
                    sigma[w] += sigma[v]
                    predecessors[w].append(v)
        dependency = [0.0] * n
        while stack:
            w = stack.pop()
            for v in predecessors[w]:
                if sigma[w]:
                    dependency[v] += (sigma[v] / sigma[w]) * (1.0 + dependency[w])
            if w != source:
                centrality[w] += dependency[w]
    scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
    return [value * scale for value in centrality]


def topk(scores: list[float], k: int) -> tuple[int, ...]:
    return tuple(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def group_mask(group: tuple[int, ...]) -> int:
    return mask_from(group)


def exact_worst_group(n: int, k: int, loss) -> tuple[tuple[int, ...], float, list[float]]:
    values: list[tuple[tuple[int, ...], float]] = []
    for group in itertools.combinations(range(n), k):
        values.append((group, loss(group_mask(group))))
    best_group, best_loss = min(values, key=lambda x: (-round(x[1], 12), x[0]))
    vals = [v for _, v in values]
    return best_group, best_loss, vals


def greedy_worst_group(n: int, k: int, loss) -> tuple[int, ...]:
    chosen: tuple[int, ...] = ()
    current = 0.0
    for _ in range(k):
        candidates = []
        for node in range(n):
            if node in chosen:
                continue
            proposal = tuple(sorted((*chosen, node)))
            value = loss(group_mask(proposal))
            candidates.append((value, -node, proposal))
        best_value, _, chosen = max(candidates)
        current = best_value
    return chosen


def group_failure_experiment(net: dict[str, Any], loss) -> list[dict[str, Any]]:
    n = net["n"]
    node_task_scores = [loss(1 << i) for i in range(n)]
    d_scores = degree_scores(net)
    b_scores = directed_betweenness(net)
    rows: list[dict[str, Any]] = []
    for k in FAILURE_GROUP_SIZES:
        exact_group, exact_value, all_values = exact_worst_group(n, k, loss)
        random_mean = mean(all_values)
        sorted_vals = sorted(all_values)
        q95 = sorted_vals[min(len(sorted_vals) - 1, math.ceil(0.95 * len(sorted_vals)) - 1)]
        methods = {
            "随机组平均": None,
            "度中心性组": topk(d_scores, k),
            "介数中心性组": topk(b_scores, k),
            "单点任务损失组": topk(node_task_scores, k),
            "贪心群体任务损失组": greedy_worst_group(n, k, loss),
            "精确最坏群体": exact_group,
        }
        for method, group in methods.items():
            value = random_mean if group is None else loss(group_mask(group))
            rows.append({
                "网络ID": net["network_id"],
                "网络族": net["family_label"],
                "节点数": n,
                "任务重叠": net["task_overlap"],
                "失效节点数": k,
                "策略": method,
                "任务服务需求损失率": value,
                "随机组平均损失": random_mean,
                "随机组95分位损失": q95,
                "精确最坏组损失": exact_value,
                "相对随机组均值增量": value - random_mean,
                "距精确最坏组差距": exact_value - value,
                "被选节点": "|".join(f"F{i+1:02d}" for i in group) if group is not None else "全体组合均值",
                "种子": net["seed"],
            })
    return rows


def attack_catalogue(n: int) -> dict[int, list[int]]:
    return {
        1: [1 << i for i in range(n)],
        2: [mask_from(group) for group in itertools.combinations(range(n), 2)],
    }


def make_protected_loss(loss, attack_mask: int, protection_mask: int, effectiveness: float) -> float:
    protected_attacked = attack_mask & protection_mask
    unprotected_attacked = attack_mask & ~protection_mask
    protected_nodes = tuple(bits(protected_attacked))
    if not protected_nodes:
        return loss(unprotected_attacked)
    expected = 0.0
    for state in range(1 << len(protected_nodes)):
        survivors = 0
        probability = 1.0
        for j, node in enumerate(protected_nodes):
            survives = bool(state & (1 << j))
            probability *= effectiveness if survives else (1.0 - effectiveness)
            if survives:
                survivors |= 1 << node
        failed_seed = unprotected_attacked | (protected_attacked & ~survivors)
        expected += probability * loss(failed_seed)
    return expected


def defense_metrics(loss, catalogue: dict[int, list[int]], protection_mask: int, effectiveness: float) -> dict[str, float]:
    per_size = {}
    all_values: list[float] = []
    for size, attacks in catalogue.items():
        values = [make_protected_loss(loss, attack, protection_mask, effectiveness) for attack in attacks]
        per_size[size] = mean(values)
        all_values.extend(values)
    all_values.sort()
    q95 = all_values[min(len(all_values) - 1, math.ceil(0.95 * len(all_values)) - 1)]
    # Equal weight between one-node and two-node disruption classes. The weights
    # are an analysis catalogue, not empirical incident frequencies.
    combined = 0.5 * (per_size[1] + per_size[2])
    return {
        "单点失效平均损失": per_size[1],
        "双点失效平均损失": per_size[2],
        "等类别综合损失": combined,
        "情景损失95分位": q95,
        "目录最坏损失": all_values[-1],
    }


def greedy_defense(n: int, budget: int, loss, catalogue, effectiveness: float) -> tuple[int, ...]:
    chosen: tuple[int, ...] = ()
    for _ in range(budget):
        candidates = []
        chosen_set = set(chosen)
        for node in range(n):
            if node in chosen_set:
                continue
            proposal = tuple(sorted((*chosen, node)))
            metrics = defense_metrics(loss, catalogue, group_mask(proposal), effectiveness)
            candidates.append((metrics["等类别综合损失"], metrics["情景损失95分位"], proposal))
        _, _, chosen = min(candidates, key=lambda x: (round(x[0], 12), round(x[1], 12), x[2]))
    return chosen


def exact_defense(n: int, budget: int, loss, catalogue, effectiveness: float) -> tuple[int, ...]:
    candidates = []
    for group in itertools.combinations(range(n), budget):
        metrics = defense_metrics(loss, catalogue, group_mask(group), effectiveness)
        candidates.append((metrics["等类别综合损失"], metrics["情景损失95分位"], group))
    return min(candidates, key=lambda x: (round(x[0], 12), round(x[1], 12), x[2]))[2]


def protection_experiment(net: dict[str, Any], loss) -> list[dict[str, Any]]:
    n = net["n"]
    catalogue = attack_catalogue(n)
    d_scores = degree_scores(net)
    b_scores = directed_betweenness(net)
    node_task_scores = [loss(1 << i) for i in range(n)]
    rng = random.Random(net["seed"] + 54321)
    baseline = defense_metrics(loss, catalogue, 0, 0.0)
    rows: list[dict[str, Any]] = []

    for effectiveness in PROTECTION_EFFECTIVENESS:
        for budget in PROTECTION_BUDGETS:
            exact_group = exact_defense(n, budget, loss, catalogue, effectiveness) if n == 16 else None
            group_group = greedy_defense(n, budget, loss, catalogue, effectiveness)
            random_groups = [tuple(sorted(rng.sample(range(n), budget))) for _ in range(RANDOM_DEFENSE_DRAWS)]
            strategies: dict[str, list[tuple[int, ...]]] = {
                "随机保护": random_groups,
                "度中心性保护": [topk(d_scores, budget)],
                "介数中心性保护": [topk(b_scores, budget)],
                "单点任务损失保护": [topk(node_task_scores, budget)],
                "贪心群体任务损失保护": [group_group],
            }
            if exact_group is not None:
                strategies["精确最优保护"] = [exact_group]

            for strategy, groups in strategies.items():
                metrics_list = [defense_metrics(loss, catalogue, group_mask(group), effectiveness) for group in groups]
                metric_names = list(metrics_list[0])
                summarized = {
                    metric: mean(item[metric] for item in metrics_list)
                    for metric in metric_names
                }
                random_sd = pstdev(item["等类别综合损失"] for item in metrics_list) if strategy == "随机保护" else 0.0
                mean_loss = summarized["等类别综合损失"]
                rows.append({
                    "网络ID": net["network_id"],
                    "网络族": net["family_label"],
                    "节点数": n,
                    "任务重叠": net["task_overlap"],
                    "保护预算_节点数": budget,
                    "保护有效性": effectiveness,
                    "策略": strategy,
                    **summarized,
                    "未保护综合损失": baseline["等类别综合损失"],
                    "相对损失降低率": (baseline["等类别综合损失"] - mean_loss) / baseline["等类别综合损失"] if baseline["等类别综合损失"] else 0.0,
                    "随机配置间损失标准差": random_sd,
                    "保护节点": ";".join("|".join(f"F{i+1:02d}" for i in group) for group in groups[:5]) + (";…" if len(groups) > 5 else ""),
                    "随机保护抽样数": len(groups) if strategy == "随机保护" else 0,
                    "种子": net["seed"],
                })
    return rows


def summarize(rows: list[dict[str, Any]], keys: list[str], metric_keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key_values, group_rows in sorted(groups.items(), key=lambda x: tuple(str(v) for v in x[0])):
        out = dict(zip(keys, key_values))
        out["网络实例数"] = len({r["网络ID"] for r in group_rows})
        for metric in metric_keys:
            values = [float(r[metric]) for r in group_rows]
            out[f"{metric}_均值"] = mean(values)
            out[f"{metric}_标准差"] = pstdev(values)
        result.append(out)
    return result


def run(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    network_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    protection_rows: list[dict[str, Any]] = []
    network_inventory: list[dict[str, Any]] = []
    network_index = 0

    for family in FAMILIES:
        for n in NETWORK_SIZES:
            for replicate in range(REPLICATES):
                net = make_network(family, n, replicate)
                loss = make_loss_function(net)
                network_index += 1
                catalogue = attack_catalogue(n)
                base = defense_metrics(loss, catalogue, 0, 0.0)
                network_inventory.append({
                    "网络ID": net["network_id"],
                    "网络族": net["family_label"],
                    "节点数": n,
                    "边数": len(net["edges"]),
                    "层数": 4,
                    "任务模板数": TASK_COUNT,
                    "任务重叠": net["task_overlap"],
                    "任务热点节点池": "|".join(f"F{i+1:02d}" for i in net["hot_nodes"]),
                    "单点失效基准损失": base["单点失效平均损失"],
                    "双点失效基准损失": base["双点失效平均损失"],
                    "等类别综合基准损失": base["等类别综合损失"],
                    "种子": net["seed"],
                })
                group_rows.extend(group_failure_experiment(net, loss))
                protection_rows.extend(protection_experiment(net, loss))
                if network_index % 20 == 0:
                    total_networks = len(FAMILIES) * len(NETWORK_SIZES) * REPLICATES
                    print(f"synthetic networks {network_index}/{total_networks}", flush=True)

    group_summary = summarize(
        group_rows,
        ["网络族", "节点数", "失效节点数", "策略"],
        ["任务服务需求损失率", "距精确最坏组差距"],
    )
    protection_summary = summarize(
        protection_rows,
        ["网络族", "节点数", "保护预算_节点数", "保护有效性", "策略"],
        ["等类别综合损失", "相对损失降低率", "情景损失95分位"],
    )

    csv_write(output_dir / "网络实例清单.csv", network_inventory)
    csv_write(output_dir / "群体失效策略比较.csv", group_rows)
    csv_write(output_dir / "群体失效汇总.csv", group_summary)
    csv_write(output_dir / "保护策略比较.csv", protection_rows)
    csv_write(output_dir / "保护策略汇总.csv", protection_summary)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": "fully synthetic scenario simulation; no real aircraft, region, service-provider, or operational records",
        "mission_boundary": "generic single-UAV, outdoor, non-emergency, point-to-point task class; only used to frame abstract task profiles",
        "network_count": len(network_inventory),
        "families": {k: v for k, v in FAMILY_LABELS.items()},
        "sizes": list(NETWORK_SIZES),
        "replicates_per_family_size": REPLICATES,
        "total_group_failure_rows": len(group_rows),
        "total_protection_rows": len(protection_rows),
        "task_templates_per_network": TASK_COUNT,
        "task_overlap_levels": ["低", "高"],
        "failure_catalogue": "all single-node and all two-node seed-failure groups, with equal weight assigned to the two failure-size classes; no empirical failure probabilities are claimed",
        "protection_effectiveness": list(PROTECTION_EFFECTIVENESS),
        "protection_budgets": list(PROTECTION_BUDGETS),
        "random_defense_draws": RANDOM_DEFENSE_DRAWS,
        "master_seed": MASTER_SEED,
        "definitions": {
            "edge": "u -> v means synthetic function v requires synthetic function u; failure propagates to descendants",
            "task_loss": "equal-weight average fraction of required service-function units unavailable across six synthetic B0-class task profiles; this is not a binary task success probability",
            "group_task_loss_centrality": "task loss caused by simultaneous failure of a node group, including downstream cascade",
            "greedy_group_protection": "iteratively choose protected nodes with greatest marginal reduction in equal-class single/pair-failure loss",
            "exact_reference": "exact worst failure group for k=1..3; exact optimal defense for N=16 only",
        },
        "limitations": [
            "Synthetic topology families and task profiles are research design choices, not empirical estimates of UAV service networks.",
            "Single/pair failure catalogue weights and protection effectiveness are scenario assumptions, not event probabilities or measured protection rates.",
            "The normalized task-loss metric is not a real task-success probability, aircraft safety measure, availability, or regional regulatory assessment.",
            "No target aircraft, geographic area, provider, real service-node list, field test, or operational log was used.",
        ],
    }
    (output_dir / "实验配置与限制.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "networks": len(network_inventory),
        "group_rows": len(group_rows),
        "protection_rows": len(protection_rows),
        "group_summary_rows": len(group_summary),
        "protection_summary_rows": len(protection_summary),
    }, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
