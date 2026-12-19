#!/usr/bin/env python3
"""Additional synthetic robustness and algorithm benchmark experiments for Paper 2 v0.4.

The experiments stay fully synthetic. They add density-matched network families,
alternative dependency propagation rules, a full q-of-r threshold grid, and a
small exact-versus-greedy scalability benchmark.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from synthetic_network_experiments import (
    FAMILY_LABELS,
    FAMILIES,
    make_network,
    mask_from,
    bits,
    topk,
    exact_worst_group,
    greedy_worst_group,
)
from redundancy_capacity_experiments import (
    attack_catalogue,
    make_requirements,
    weighted_metrics,
    weighted_greedy_defense,
    weighted_exact_defense,
)


MASTER_SEED = 20261122
PROPAGATION_RULES = ("OR-any-parent", "MAJ-majority", "AND-all-parents")
SUPPLY_GRID = tuple((r, q) for r in range(1, 5) for q in range(1, r + 1))
PROTECTION_BUDGET = 3
PROTECTION_EFFECTIVENESS = 1.0
PAIR_WEIGHT = 0.5


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def matched_network(family: str, n: int, replicate: int) -> dict[str, Any]:
    """Build a four-layer DAG with exactly two incoming dependencies per non-root node."""
    net = make_network(family, n, replicate)
    seed = MASTER_SEED + (FAMILIES.index(family) + 1) * 100_000 + n * 100 + replicate
    rng = random.Random(seed)
    layers = net["layers"]
    edges: set[tuple[int, int]] = set()
    out_degree = [0] * n

    def add(u: int, v: int) -> None:
        if (u, v) not in edges:
            edges.add((u, v))
            out_degree[u] += 1

    hubs = {layer: rng.choice(layers[layer]) for layer in range(3)} if family == "hub" else {}
    for layer_index in range(1, len(layers)):
        previous = layers[layer_index - 1]
        older = layers[layer_index - 2] if layer_index >= 2 else []
        upstream = [node for prior in layers[:layer_index] for node in prior]
        for position, v in enumerate(layers[layer_index]):
            if family == "serial":
                parents = rng.sample(previous, 2)
            elif family == "hub":
                hub = hubs[layer_index - 1]
                other = rng.choice([u for u in previous if u != hub])
                parents = [hub, other]
            elif family == "distributed":
                if older:
                    parents = [rng.choice(previous), rng.choice(older)]
                else:
                    parents = rng.sample(previous, 2)
            elif family == "modular":
                module = position % 2
                same_module = [u for j, u in enumerate(previous) if j % 2 == module]
                parents = rng.sample(same_module, 2)
            elif family == "random_dag":
                parents = rng.sample(upstream, 2)
            elif family == "preferential_dag":
                remaining = upstream.copy()
                parents = []
                for _ in range(2):
                    weights = [out_degree[u] + 1 for u in remaining]
                    parent = rng.choices(remaining, weights=weights, k=1)[0]
                    parents.append(parent)
                    remaining.remove(parent)
            else:
                raise ValueError(f"Unknown network family: {family}")
            for u in parents:
                add(u, v)

    children = [0] * n
    parents_mask = [0] * n
    for u, v in edges:
        children[u] |= 1 << v
        parents_mask[v] |= 1 << u

    net.update({
        "family": family,
        "family_label": FAMILY_LABELS[family],
        "n": n,
        "replicate": replicate,
        "seed": seed,
        "network_id": f"MATCHED_{family.upper()}_N{n}_R{replicate:02d}",
        "edges": sorted(edges),
        "children": children,
        "parents": parents_mask,
        "out_degree": out_degree,
        "density_matched": True,
    })
    expected_edges = 2 * (n - len(layers[0]))
    if len(edges) != expected_edges or any(parents_mask[v].bit_count() != 2 for layer in layers[1:] for v in layer):
        raise AssertionError("Density-matched generator failed its exact in-degree condition")
    return net


def requirements_for_r(net: dict[str, Any], provider_count: int) -> list[list[int]]:
    """Create nested synthetic provider sets with r distinct providers in each stage."""
    rng = random.Random(net["seed"] + 880_000 + provider_count * 101)
    high_overlap = net["task_overlap"] == "高"
    core_pools = {}
    for layer_index, layer in enumerate(net["layers"]):
        core_rng = random.Random(net["seed"] + 990_001 + layer_index)
        core_size = min(len(layer), max(2, (len(layer) + 1) // 2))
        core_pools[layer_index] = set(core_rng.sample(layer, core_size))
    task_requirements: list[list[int]] = []
    for task_mask in net["tasks"]:
        stage_masks = []
        for layer_index, layer in enumerate(net["layers"]):
            primary_nodes = [node for node in bits(task_mask) if node in layer]
            if len(primary_nodes) != 1:
                raise ValueError("Each synthetic task must have one primary provider per stage")
            primary = primary_nodes[0]
            available = [node for node in layer if node != primary]
            if high_overlap:
                preferred = [node for node in available if node in core_pools[layer_index]]
                other = [node for node in available if node not in core_pools[layer_index]]
                rng.shuffle(preferred)
                rng.shuffle(other)
                ordered = preferred + other
            else:
                rng.shuffle(available)
                ordered = available
            providers = [primary, *ordered[:provider_count - 1]]
            stage_masks.append(mask_from(providers))
        task_requirements.append(stage_masks)
    return task_requirements


def loss_with_rule(net: dict[str, Any], requirements: list[list[int]], q: int, rule: str):
    """Task-stage loss after one of three deterministic dependency rules."""
    parents = net["parents"]
    cache: dict[int, float] = {0: 0.0}

    def loss(seed_mask: int) -> float:
        if seed_mask in cache:
            return cache[seed_mask]
        failed = seed_mask
        # Topological pass is sufficient because every edge points to a later layer.
        for layer in net["layers"][1:]:
            for v in layer:
                if failed & (1 << v):
                    continue
                parent_mask = parents[v]
                degree = parent_mask.bit_count()
                failed_parents = (parent_mask & failed).bit_count()
                if not degree:
                    continue
                if rule == "OR-any-parent":
                    threshold = 1
                elif rule == "AND-all-parents":
                    threshold = degree
                elif rule == "MAJ-majority":
                    threshold = degree // 2 + 1
                else:
                    raise ValueError(f"Unknown propagation rule: {rule}")
                if failed_parents >= threshold:
                    failed |= 1 << v
        failed_stages = 0
        for task in requirements:
            for provider_mask in task:
                available = (provider_mask & ~failed).bit_count()
                if available < q:
                    failed_stages += 1
        value = failed_stages / (len(requirements) * len(net["layers"]))
        cache[seed_mask] = value
        return value

    return loss


def percent_reduction(loss, catalogue, group, eta: float, pair_weight: float) -> float:
    base = weighted_metrics(loss, catalogue, 0, 0.0, pair_weight)["等类别综合损失"]
    protected = weighted_metrics(loss, catalogue, mask_from(group), eta, pair_weight)["等类别综合损失"]
    return (base - protected) / base if base else 0.0


def network_inventory(networks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for net in networks:
        rows.append({
            "网络ID": net["network_id"],
            "生成机制": net["family_label"],
            "节点数": net["n"],
            "重复编号": net["replicate"],
            "边数": len(net["edges"]),
            "网络密度": len(net["edges"]) / (net["n"] * (net["n"] - 1)),
            "平均入度": statistics.mean(mask.bit_count() for mask in net["parents"]),
            "任务重叠": net["task_overlap"],
            "种子": net["seed"],
        })
    return rows


def run_density_matched(output_dir: Path, networks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    attack_rows = []
    protection_rows = []
    algorithm_rows = []
    catalogue_cache: dict[int, dict[int, list[int]]] = {}
    for idx, net in enumerate(networks, start=1):
        n = net["n"]
        requirements = requirements_for_r(net, 3)
        loss = loss_with_rule(net, requirements, 1, "OR-any-parent")
        exact_group, exact_value, _ = exact_worst_group(n, 3, loss)
        greedy_group = greedy_worst_group(n, 3, loss)
        single_group = topk([loss(1 << i) for i in range(n)], 3)
        for method, group in (("精确最坏组", exact_group), ("群体贪心组", greedy_group), ("单点损失排序组", single_group)):
            value = loss(mask_from(group))
            attack_rows.append({
                "网络ID": net["network_id"], "生成机制": net["family_label"], "节点数": n,
                "供给情景": "1-of-3", "失效节点数": 3, "策略": method,
                "任务阶段损失率": value, "精确最坏损失": exact_value,
                "距精确最坏值": exact_value - value,
                "精确最优比": value / exact_value if exact_value else 1.0,
            })
        catalog = catalogue_cache.setdefault(n, attack_catalogue(n))
        base_metrics = weighted_metrics(loss, catalog, 0, 0.0, PAIR_WEIGHT)
        group_defense = weighted_greedy_defense(n, PROTECTION_BUDGET, loss, catalog, PROTECTION_EFFECTIVENESS, PAIR_WEIGHT)
        single_defense = topk([loss(1 << i) for i in range(n)], PROTECTION_BUDGET)
        exact_defense = None
        if n == 16 and net["replicate"] < 5:
            exact_defense = weighted_exact_defense(n, PROTECTION_BUDGET, loss, catalog, PROTECTION_EFFECTIVENESS, PAIR_WEIGHT)
        defense_results = [("群体损失保护贪心", group_defense), ("单点损失保护", single_defense)]
        if exact_defense is not None:
            defense_results.append(("精确保护最优", exact_defense))
        red_by_method = {}
        for method, group in defense_results:
            metrics = weighted_metrics(loss, catalog, mask_from(group), PROTECTION_EFFECTIVENESS, PAIR_WEIGHT)
            reduction = (base_metrics["等类别综合损失"] - metrics["等类别综合损失"]) / base_metrics["等类别综合损失"] if base_metrics["等类别综合损失"] else 0.0
            red_by_method[method] = reduction
            protection_rows.append({
                "网络ID": net["network_id"], "生成机制": net["family_label"], "节点数": n,
                "供给情景": "1-of-3", "预算": PROTECTION_BUDGET, "保护有效性": PROTECTION_EFFECTIVENESS,
                "策略": method, "相对损失降低率": reduction,
                "综合期望损失": metrics["等类别综合损失"], "未保护损失": base_metrics["等类别综合损失"],
                "保护节点": "|".join(f"F{i+1:02d}" for i in group),
            })
        if exact_defense is not None:
            algorithm_rows.append({
                "网络ID": net["network_id"], "生成机制": net["family_label"], "节点数": n,
                "算法任务": "b=3精确保护对照", "贪心损失": protection_rows[-3]["综合期望损失"],
                "精确损失": protection_rows[-1]["综合期望损失"],
                "绝对差": protection_rows[-3]["综合期望损失"] - protection_rows[-1]["综合期望损失"],
                "精确命中": abs(protection_rows[-3]["综合期望损失"] - protection_rows[-1]["综合期望损失"]) <= 1e-10,
            })
        if idx % 20 == 0:
            print(f"density-matched networks {idx}/{len(networks)}", flush=True)
    return attack_rows, protection_rows, algorithm_rows


def run_threshold_propagation_grid(networks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for idx, net in enumerate(networks, start=1):
        n = net["n"]
        for r, q in SUPPLY_GRID:
            requirements = requirements_for_r(net, r)
            for rule in PROPAGATION_RULES:
                loss = loss_with_rule(net, requirements, q, rule)
                exact_group, exact_value, _ = exact_worst_group(n, 3, loss)
                greedy_group = greedy_worst_group(n, 3, loss)
                single_group = topk([loss(1 << i) for i in range(n)], 3)
                greedy_value = loss(mask_from(greedy_group))
                single_value = loss(mask_from(single_group))
                rows.append({
                    "网络ID": net["network_id"], "生成机制": net["family_label"], "节点数": n,
                    "供给源数_r": r, "最低门槛_q": q, "传播规则": rule, "失效节点数": 3,
                    "精确最坏损失": exact_value, "群体贪心损失": greedy_value,
                    "单点排序组损失": single_value,
                    "贪心距最优值": exact_value - greedy_value,
                    "贪心最优比": greedy_value / exact_value if exact_value else 1.0,
                    "贪心精确命中": abs(exact_value - greedy_value) <= 1e-10,
                })
        if idx % 10 == 0:
            print(f"threshold-propagation robustness {idx}/{len(networks)}", flush=True)
    return rows


def run_scalability_benchmark(networks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for idx, net in enumerate(networks, start=1):
        n = net["n"]
        requirements = requirements_for_r(net, 3)
        for k in (1, 2, 3):
            # Use separate caches so exact enumeration does not warm the greedy timer.
            exact_loss = loss_with_rule(net, requirements, 1, "OR-any-parent")
            greedy_loss = loss_with_rule(net, requirements, 1, "OR-any-parent")
            start = time.perf_counter()
            exact_group, exact_value, _ = exact_worst_group(n, k, exact_loss)
            exact_seconds = time.perf_counter() - start
            start = time.perf_counter()
            greedy_group = greedy_worst_group(n, k, greedy_loss)
            greedy_seconds = time.perf_counter() - start
            greedy_value = greedy_loss(mask_from(greedy_group))
            rows.append({
                "网络ID": net["network_id"], "生成机制": net["family_label"], "节点数": n,
                "失效节点数": k, "供给情景": "1-of-3", "传播规则": "OR-any-parent",
                "精确损失": exact_value, "贪心损失": greedy_value,
                "绝对最优差距": exact_value - greedy_value,
                "最优比": greedy_value / exact_value if exact_value else 1.0,
                "精确命中": abs(exact_value - greedy_value) <= 1e-10,
                "精确枚举秒": exact_seconds, "贪心秒": greedy_seconds,
                "组合数": math.comb(n, k),
            })
        if idx % 10 == 0:
            print(f"scalability networks {idx}/{len(networks)}", flush=True)
    return rows


def summarize_rows(rows: list[dict[str, Any]], key_fields: list[str], value_fields: list[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        buckets.setdefault(key, []).append(row)
    result = []
    for key, group in sorted(buckets.items(), key=lambda x: tuple(str(y) for y in x[0])):
        item = dict(zip(key_fields, key))
        item["网络实例数"] = len({x.get("网络ID") for x in group})
        for metric in value_fields:
            values = [float(x[metric]) for x in group]
            item[f"{metric}_均值"] = statistics.mean(values)
            item[f"{metric}_标准差"] = statistics.pstdev(values)
        result.append(item)
    return result


def run(output_dir: Path, reps_main: int = 20, reps_sensitivity: int = 5, reps_large: int = 5) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    matched = [matched_network(fam, n, rep) for fam in FAMILIES for n in (16, 32) for rep in range(reps_main)]
    sens = [make_network(fam, n, rep) for fam in FAMILIES for n in (16, 32) for rep in range(reps_sensitivity)]
    large = [matched_network(fam, 64, rep) for fam in FAMILIES for rep in range(reps_large)]
    scale_sample = [
        matched_network(fam, n, rep)
        for fam in FAMILIES for n in (16, 32) for rep in range(reps_sensitivity)
    ] + large

    csv_write(output_dir / "密度匹配_网络清单.csv", network_inventory(matched + large))
    attack_rows, protection_rows, defense_benchmark = run_density_matched(output_dir, matched)
    csv_write(output_dir / "密度匹配_群体失效比较.csv", attack_rows)
    csv_write(output_dir / "密度匹配_保护策略比较.csv", protection_rows)
    csv_write(output_dir / "精确保护_对照.csv", defense_benchmark)

    threshold_rows = run_threshold_propagation_grid(sens)
    csv_write(output_dir / "传播规则与供给门槛稳健性.csv", threshold_rows)

    scale_rows = run_scalability_benchmark(scale_sample)
    csv_write(output_dir / "算法规模对照.csv", scale_rows)

    summaries = {
        "density_protection_by_family": summarize_rows(
            [r for r in protection_rows if r["策略"] in ("群体损失保护贪心", "单点损失保护")],
            ["生成机制", "策略"], ["相对损失降低率"]),
        "density_attack_by_family": summarize_rows(
            attack_rows, ["生成机制", "策略"], ["任务阶段损失率", "距精确最坏值"]),
        "propagation_supply_grid": summarize_rows(
            threshold_rows, ["传播规则", "供给源数_r", "最低门槛_q"],
            ["群体贪心损失", "贪心距最优值", "贪心最优比", "贪心精确命中"]),
        "scalability_by_size": summarize_rows(
            scale_rows, ["节点数", "失效节点数"], ["最优比", "精确枚举秒", "贪心秒"]),
    }
    (output_dir / "补强实验汇总.json").write_text(json.dumps({
        "settings": {
            "master_seed": MASTER_SEED,
            "density_matched_rule": "exactly two incoming dependency edges per non-root node",
            "main_networks": len(matched),
            "sensitivity_networks": len(sens),
            "large_networks": len(large),
            "supply_grid": [{"r": r, "q": q} for r, q in SUPPLY_GRID],
            "propagation_rules": list(PROPAGATION_RULES),
            "protection_budget": PROTECTION_BUDGET,
            "protection_effectiveness": PROTECTION_EFFECTIVENESS,
            "pair_weight": PAIR_WEIGHT,
            "synthetic_only": True,
            "limitations": [
                "All service networks and task profiles are researcher-defined synthetic scenarios.",
                "Density matching fixes the edge count and in-degree for each network size, but does not match every structural statistic.",
                "Alternative propagation rules are sensitivity scenarios and are not empirically calibrated.",
                "The exact protection benchmark is limited to n=16 and a sampled set of networks.",
            ],
        },
        "summaries": summaries,
        "counts": {
            "density_attack_rows": len(attack_rows),
            "density_protection_rows": len(protection_rows),
            "exact_protection_benchmark_rows": len(defense_benchmark),
            "threshold_propagation_rows": len(threshold_rows),
            "scalability_rows": len(scale_rows),
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"main_networks": len(matched), "sensitivity_networks": len(sens), "large_networks": len(large), "counts": {
        "density_attack_rows": len(attack_rows), "density_protection_rows": len(protection_rows),
        "exact_protection_benchmark_rows": len(defense_benchmark), "threshold_propagation_rows": len(threshold_rows),
        "scalability_rows": len(scale_rows)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps-main", type=int, default=20)
    parser.add_argument("--reps-sensitivity", type=int, default=5)
    parser.add_argument("--reps-large", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.reps_main, args.reps_sensitivity, args.reps_large), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
