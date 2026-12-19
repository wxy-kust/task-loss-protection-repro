#!/usr/bin/env python3
"""Sensitivity experiments with backup providers and service-capacity thresholds.

All provider sets and task requirements remain synthetic. This extension uses
the same dependency DAGs as the base experiment and changes only the task
service logic: each task-stage requires q available providers out of r.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from synthetic_network_experiments import (
    FAMILY_LABELS,
    FAMILIES,
    NETWORK_SIZES,
    PROTECTION_BUDGETS,
    PROTECTION_EFFECTIVENESS,
    RANDOM_DEFENSE_DRAWS,
    REPLICATES,
    attack_catalogue,
    bits,
    degree_scores,
    directed_betweenness,
    greedy_worst_group,
    group_mask,
    make_network,
    mask_from,
    topk,
)


SCENARIOS = (
    (1, 1, "单一供给（1-of-1）"),
    (2, 1, "备份供给（1-of-2）"),
    (3, 1, "多源冗余（1-of-3）"),
    (3, 2, "容量门槛（2-of-3）"),
)
PAIR_WEIGHTS = (0.25, 0.50, 0.75)


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_requirements(net: dict[str, Any], provider_count: int) -> list[list[int]]:
    """Return six task profiles, each with one provider bitmask per layer.

    The original single-provider task node stays in each requirement set.
    Extra providers form a nested, deterministic extension of the baseline.
    High-overlap task profiles draw backups preferentially from shared pools.
    """
    rng = random.Random(net["seed"] + 880_000 + provider_count * 101)
    overlap_high = net["task_overlap"] == "高"
    core_pools = {}
    for layer_index, layer in enumerate(net["layers"]):
        core_rng = random.Random(net["seed"] + 990_001 + layer_index)
        core_size = min(len(layer), max(2, (len(layer) + 1) // 2))
        core_pools[layer_index] = set(core_rng.sample(layer, core_size))

    task_requirements: list[list[int]] = []
    for task_index, task_mask in enumerate(net["tasks"]):
        stage_masks: list[int] = []
        for layer_index, layer in enumerate(net["layers"]):
            primary_nodes = [node for node in bits(task_mask) if node in layer]
            if len(primary_nodes) != 1:
                raise ValueError(f"Task {task_index} must have one primary per layer")
            primary = primary_nodes[0]
            available = [node for node in layer if node != primary]
            if overlap_high:
                preferred = [node for node in available if node in core_pools[layer_index]]
                secondary = [node for node in available if node not in core_pools[layer_index]]
                rng.shuffle(preferred)
                rng.shuffle(secondary)
                ordered = preferred + secondary
            else:
                rng.shuffle(available)
                ordered = available
            providers = [primary, *ordered[: provider_count - 1]]
            stage_masks.append(mask_from(providers))
        task_requirements.append(stage_masks)
    return task_requirements


def make_threshold_loss(net: dict[str, Any], requirements: list[list[int]], threshold: int):
    children = net["children"]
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
        failed_stages = 0
        for task in requirements:
            for provider_mask in task:
                available_count = (provider_mask & ~failed).bit_count()
                if available_count < threshold:
                    failed_stages += 1
        loss_value = failed_stages / (len(requirements) * len(net["layers"]))
        cache[seed_mask] = loss_value
        return loss_value

    return loss


def exact_worst_groups(n: int, group_size: int, loss):
    all_pairs = []
    for group in itertools.combinations(range(n), group_size):
        all_pairs.append((group, loss(mask_from(group))))
    best_group, best_loss = min(all_pairs, key=lambda item: (-round(item[1], 12), item[0]))
    vals = [value for _, value in all_pairs]
    return best_group, best_loss, vals


def group_failure_rows(net: dict[str, Any], provider_count: int, threshold: int, scenario: str, loss) -> list[dict[str, Any]]:
    n = net["n"]
    node_scores = [loss(1 << i) for i in range(n)]
    degree = degree_scores(net)
    between = directed_betweenness(net)
    rows = []
    for group_size in (1, 2, 3):
        exact_group, exact_value, all_values = exact_worst_groups(n, group_size, loss)
        random_mean = statistics.mean(all_values)
        sorted_values = sorted(all_values)
        q95 = sorted_values[min(len(sorted_values) - 1, int(0.95 * len(sorted_values)))]
        methods = {
            "随机组平均": None,
            "度中心性组": topk(degree, group_size),
            "介数中心性组": topk(between, group_size),
            "单点任务损失组": topk(node_scores, group_size),
            "贪心群体任务损失组": greedy_worst_group(n, group_size, loss),
            "精确最坏群体": exact_group,
        }
        for method, group in methods.items():
            value = random_mean if group is None else loss(mask_from(group))
            rows.append({
                "网络ID": net["network_id"],
                "网络族": net["family_label"],
                "节点数": n,
                "任务重叠": net["task_overlap"],
                "供给情景": scenario,
                "服务源数_r": provider_count,
                "容量阈值_q": threshold,
                "失效节点数": group_size,
                "策略": method,
                "任务服务需求损失率": value,
                "随机组平均损失": random_mean,
                "随机组95分位损失": q95,
                "精确最坏组损失": exact_value,
                "距精确最坏组差距": exact_value - value,
                "被选节点": "|".join(f"F{i+1:02d}" for i in group) if group is not None else "全体组合均值",
                "种子": net["seed"],
            })
    return rows


def weighted_metrics(loss, catalogue: dict[int, list[int]], protection_mask: int, effectiveness: float, pair_weight: float) -> dict[str, float]:
    per_size: dict[int, list[float]] = {}
    all_values = []
    for size, attacks in catalogue.items():
        values = [make_protected_loss(loss, attack, protection_mask, effectiveness) for attack in attacks]
        per_size[size] = values
        all_values.extend(values)
    single_mean = statistics.mean(per_size[1])
    pair_mean = statistics.mean(per_size[2])
    sorted_values = sorted(all_values)
    q95 = sorted_values[min(len(sorted_values) - 1, int(0.95 * len(sorted_values)))]
    return {
        "单点失效平均损失": single_mean,
        "双点失效平均损失": pair_mean,
        "等类别综合损失": (1 - pair_weight) * single_mean + pair_weight * pair_mean,
        "情景损失95分位": q95,
        "目录最坏损失": max(all_values),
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


def weighted_greedy_defense(n: int, budget: int, loss, catalogue, effectiveness: float, pair_weight: float):
    chosen: tuple[int, ...] = ()
    for _ in range(budget):
        candidates = []
        for node in range(n):
            if node in chosen:
                continue
            proposal = tuple(sorted((*chosen, node)))
            metrics = weighted_metrics(loss, catalogue, mask_from(proposal), effectiveness, pair_weight)
            candidates.append((metrics["等类别综合损失"], metrics["情景损失95分位"], proposal))
        chosen = min(candidates, key=lambda item: (round(item[0], 12), round(item[1], 12), item[2]))[2]
    return chosen


def weighted_exact_defense(n: int, budget: int, loss, catalogue, effectiveness: float, pair_weight: float):
    best = None
    for group in itertools.combinations(range(n), budget):
        metrics = weighted_metrics(loss, catalogue, mask_from(group), effectiveness, pair_weight)
        candidate = (metrics["等类别综合损失"], metrics["情景损失95分位"], group)
        if best is None or (round(candidate[0], 12), round(candidate[1], 12), candidate[2]) < (round(best[0], 12), round(best[1], 12), best[2]):
            best = candidate
    return best[2]


def protection_rows(net: dict[str, Any], provider_count: int, threshold: int, scenario: str, loss, pair_weight: float, scenario_tag: str) -> list[dict[str, Any]]:
    n = net["n"]
    catalogue = attack_catalogue(n)
    degree = degree_scores(net)
    between = directed_betweenness(net)
    node_scores = [loss(1 << i) for i in range(n)]
    rng = random.Random(net["seed"] + 54_321)
    baseline = weighted_metrics(loss, catalogue, 0, 0.0, pair_weight)
    rows = []
    for effectiveness in PROTECTION_EFFECTIVENESS:
        for budget in PROTECTION_BUDGETS:
            exact_group = weighted_exact_defense(n, budget, loss, catalogue, effectiveness, pair_weight) if n == 16 else None
            groups = {
                "度中心性保护": [topk(degree, budget)],
                "介数中心性保护": [topk(between, budget)],
                "单点任务损失保护": [topk(node_scores, budget)],
                "贪心群体任务损失保护": [weighted_greedy_defense(n, budget, loss, catalogue, effectiveness, pair_weight)],
                "随机保护": [tuple(sorted(rng.sample(range(n), budget))) for _ in range(RANDOM_DEFENSE_DRAWS)],
            }
            if exact_group is not None:
                groups["精确最优保护"] = [exact_group]
            for method, defense_groups in groups.items():
                per_group_metrics = [weighted_metrics(loss, catalogue, mask_from(group), effectiveness, pair_weight) for group in defense_groups]
                mean_loss = statistics.mean(item["等类别综合损失"] for item in per_group_metrics)
                rows.append({
                    "网络ID": net["network_id"],
                    "网络族": net["family_label"],
                    "节点数": n,
                    "任务重叠": net["task_overlap"],
                    "供给情景": scenario,
                    "服务源数_r": provider_count,
                    "容量阈值_q": threshold,
                    "保护预算_节点数": budget,
                    "保护有效性": effectiveness,
                    "双点失效类别权重": pair_weight,
                    "权重敏感性组": scenario_tag,
                    "策略": method,
                    "单点失效平均损失": statistics.mean(item["单点失效平均损失"] for item in per_group_metrics),
                    "双点失效平均损失": statistics.mean(item["双点失效平均损失"] for item in per_group_metrics),
                    "等类别综合损失": mean_loss,
                    "未保护综合损失": baseline["等类别综合损失"],
                    "相对损失降低率": (baseline["等类别综合损失"] - mean_loss) / baseline["等类别综合损失"] if baseline["等类别综合损失"] else 0.0,
                    "情景损失95分位": statistics.mean(item["情景损失95分位"] for item in per_group_metrics),
                    "保护节点": ";".join("|".join(f"F{i+1:02d}" for i in group) for group in defense_groups[:5]) + (";…" if len(defense_groups) > 5 else ""),
                    "随机保护抽样数": len(defense_groups) if method == "随机保护" else 0,
                    "种子": net["seed"],
                })
    return rows


def summarize(rows: list[dict[str, Any]], keys: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key_values, group_rows in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        out = dict(zip(keys, key_values))
        out["网络实例数"] = len({row["网络ID"] for row in group_rows})
        for metric in metrics:
            values = [float(row[metric]) for row in group_rows]
            out[f"{metric}_均值"] = statistics.mean(values)
            out[f"{metric}_标准差"] = statistics.pstdev(values)
        result.append(out)
    return result


def run(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    group_rows: list[dict[str, Any]] = []
    protection_main: list[dict[str, Any]] = []
    protection_weight_sensitivity: list[dict[str, Any]] = []
    synergy_rows: list[dict[str, Any]] = []
    network_count = 0

    for family in FAMILIES:
        for n in NETWORK_SIZES:
            for replicate in range(REPLICATES):
                net = make_network(family, n, replicate)
                network_count += 1
                for provider_count, threshold, scenario in SCENARIOS:
                    requirements = make_requirements(net, provider_count)
                    loss = make_threshold_loss(net, requirements, threshold)
                    group_rows.extend(group_failure_rows(net, provider_count, threshold, scenario, loss))
                    protection_main.extend(protection_rows(net, provider_count, threshold, scenario, loss, 0.5, "单点/双点各50%"))

                    # Reweight the pair-failure class only in the strict 2-of-3
                    # capacity case, where joint failures should matter most.
                    if provider_count == 3 and threshold == 2:
                        for pair_weight in PAIR_WEIGHTS:
                            protection_weight_sensitivity.extend(
                                protection_rows(net, provider_count, threshold, scenario, loss, pair_weight, "容量门槛2-of-3")
                            )

                    if provider_count == 3 and threshold == 2:
                        single = [loss(1 << i) for i in range(n)]
                        pair_synergies = []
                        for u, v in itertools.combinations(range(n), 2):
                            pair_value = loss((1 << u) | (1 << v))
                            pair_synergies.append(pair_value - max(single[u], single[v]))
                        synergy_rows.append({
                            "网络ID": net["network_id"],
                            "网络族": net["family_label"],
                            "节点数": n,
                            "任务重叠": net["task_overlap"],
                            "供给情景": scenario,
                            "节点对数": len(pair_synergies),
                            "平均群体互补增量": statistics.mean(pair_synergies),
                            "正互补节点对比例": sum(value > 1e-10 for value in pair_synergies) / len(pair_synergies),
                            "最大群体互补增量": max(pair_synergies),
                            "种子": net["seed"],
                        })
                if network_count % 20 == 0:
                    total_networks = len(FAMILIES) * len(NETWORK_SIZES) * REPLICATES
                    print(f"extension networks {network_count}/{total_networks}", flush=True)

    group_summary = summarize(
        group_rows,
        ["供给情景", "网络族", "节点数", "失效节点数", "策略"],
        ["任务服务需求损失率", "距精确最坏组差距"],
    )
    protection_summary = summarize(
        protection_main,
        ["供给情景", "网络族", "节点数", "保护预算_节点数", "保护有效性", "策略"],
        ["等类别综合损失", "相对损失降低率", "情景损失95分位"],
    )
    weight_summary = summarize(
        protection_weight_sensitivity,
        ["供给情景", "双点失效类别权重", "网络族", "节点数", "保护预算_节点数", "保护有效性", "策略"],
        ["等类别综合损失", "相对损失降低率"],
    )
    synergy_summary = summarize(
        synergy_rows,
        ["供给情景", "网络族", "节点数"],
        ["平均群体互补增量", "正互补节点对比例", "最大群体互补增量"],
    )

    csv_write(output_dir / "备份容量_群体失效比较.csv", group_rows)
    csv_write(output_dir / "备份容量_群体失效汇总.csv", group_summary)
    csv_write(output_dir / "备份容量_保护策略比较.csv", protection_main)
    csv_write(output_dir / "备份容量_保护策略汇总.csv", protection_summary)
    csv_write(output_dir / "双点失效权重敏感性.csv", protection_weight_sensitivity)
    csv_write(output_dir / "双点权重敏感性汇总.csv", weight_summary)
    csv_write(output_dir / "群体互补效应.csv", synergy_rows)
    csv_write(output_dir / "群体互补效应汇总.csv", synergy_summary)

    metadata = {
        "network_count": network_count,
        "network_families": {key: FAMILY_LABELS[key] for key in FAMILIES},
        "sizes": list(NETWORK_SIZES),
        "replicates_per_family_size": REPLICATES,
        "task_logic": "Each task has four stages; a stage is unavailable when fewer than q of its r synthetic providers survive. Failure still cascades through the same dependency DAG.",
        "paired_design": "The original primary provider is retained; backup providers are added from the same synthetic service layer. High-overlap profiles preferentially reuse a synthetic hot pool.",
        "scenarios": [{"r": r, "q": q, "label": label} for r, q, label in SCENARIOS],
        "pair_failure_class_weights": list(PAIR_WEIGHTS),
        "pair_weight_scope": "The 0.25/0.50/0.75 pair-class weight sensitivity is applied to the 2-of-3 capacity-threshold scenario only; the main experiment uses 0.50.",
        "protection_effectiveness": list(PROTECTION_EFFECTIVENESS),
        "protection_budgets": list(PROTECTION_BUDGETS),
        "random_defense_draws": RANDOM_DEFENSE_DRAWS,
        "group_rows": len(group_rows),
        "protection_rows": len(protection_main),
        "pair_weight_rows": len(protection_weight_sensitivity),
        "synergy_rows": len(synergy_rows),
        "limitations": [
            "The q-of-r provider and task-stage rules are synthetic capacity/backup scenarios, not measured aviation service capacity.",
            "The added providers are selected from the same synthetic layer as the primary and do not represent actual suppliers or regulated alternates.",
            "Pair-class weights and protection effectiveness remain scenario assumptions, not empirical event rates or measured defense success.",
            "Results can establish conditional algorithm behavior and sensitivity within this design only; they do not establish field performance or real-world safety.",
        ],
    }
    (output_dir / "备份容量实验设定.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_json = {
        "counts": {
            "networks": network_count,
            "group_rows": len(group_rows),
            "protection_rows": len(protection_main),
            "pair_weight_rows": len(protection_weight_sensitivity),
            "synergy_rows": len(synergy_rows),
        },
        "group_summary": group_summary,
        "protection_summary": protection_summary,
        "pair_weight_summary": weight_summary,
        "synergy_summary": synergy_summary,
        "settings": metadata,
    }
    (output_dir / "备份容量实验汇总.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary_json["counts"], ensure_ascii=False))
    return summary_json


def main() -> None:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
