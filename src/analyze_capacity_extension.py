#!/usr/bin/env python3
"""Summarize the backup-provider/capacity extension at paper-ready levels."""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows, keys, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for key_tuple, members in sorted(grouped.items(), key=lambda item: tuple(str(value) for value in item[0])):
        entry = dict(zip(keys, key_tuple))
        entry["网络实例数"] = len({row["网络ID"] for row in members})
        for metric in metrics:
            values = [float(row[metric]) for row in members]
            entry[f"{metric}_均值"] = statistics.mean(values)
            entry[f"{metric}_标准差"] = statistics.pstdev(values)
        output.append(entry)
    return output


def paired_differences(rows, scenario, budget="3", effectiveness="1.0"):
    selected = [
        row for row in rows
        if row["供给情景"] == scenario
        and row["保护预算_节点数"] == budget
        and row["保护有效性"] == effectiveness
    ]
    by_network = {}
    for row in selected:
        by_network.setdefault(row["网络ID"], {"网络族": row["网络族"], "节点数": row["节点数"]})[row["策略"]] = float(row["相对损失降低率"])
    return {
        network_id: {**values, "difference": values["贪心群体任务损失保护"] - values["单点任务损失保护"]}
        for network_id, values in by_network.items()
        if "贪心群体任务损失保护" in values and "单点任务损失保护" in values
    }


def stratified_bootstrap_ci(records, seed, draws=10000):
    """Percentile CI for paired synthetic-network differences, stratified by family × size."""
    strata = defaultdict(list)
    for row in records:
        strata[(row["网络族"], row["节点数"])].append(float(row["difference"]))
    point = statistics.mean(value for values in strata.values() for value in values)
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        sample = []
        for values in strata.values():
            sample.extend(rng.choice(values) for _ in values)
        estimates.append(statistics.mean(sample))
    estimates.sort()
    return {
        "平均配对降损差": point,
        "bootstrap95下限": estimates[int(0.025 * draws)],
        "bootstrap95上限": estimates[min(draws - 1, int(0.975 * draws))],
        "重复抽样次数": draws,
        "分层规则": "网络生成机制 × 节点规模",
    }


def main() -> None:
    group = read_csv("备份容量_群体失效比较.csv")
    protection = read_csv("备份容量_保护策略比较.csv")
    weight = read_csv("双点失效权重敏感性.csv")
    synergy = read_csv("群体互补效应.csv")
    base = json.loads((DATA / "备份容量实验汇总.json").read_text(encoding="utf-8"))

    group_topline = aggregate(group, ["供给情景", "服务源数_r", "容量阈值_q", "失效节点数", "策略"], ["任务服务需求损失率", "距精确最坏组差距"])
    protection_topline = aggregate(protection, ["供给情景", "服务源数_r", "容量阈值_q", "保护预算_节点数", "保护有效性", "策略"], ["等类别综合损失", "相对损失降低率"])
    weight_topline = aggregate(weight, ["双点失效类别权重", "保护预算_节点数", "保护有效性", "策略"], ["等类别综合损失", "相对损失降低率"])
    synergy_topline = aggregate(synergy, ["供给情景"], ["平均群体互补增量", "正互补节点对比例", "最大群体互补增量"])

    exact_group = []
    for scenario in sorted({row["供给情景"] for row in group}):
        for k in ("1", "2", "3"):
            rows = [row for row in group if row["供给情景"] == scenario and row["失效节点数"] == k and row["策略"] == "贪心群体任务损失组"]
            exact_group.append({
                "供给情景": scenario,
                "失效节点数": int(k),
                "平均绝对差距": statistics.mean(float(row["距精确最坏组差距"]) for row in rows),
                "精确命中率": sum(float(row["距精确最坏组差距"]) <= 1e-10 for row in rows) / len(rows),
            })

    pairwise_protection = []
    weights = sorted({row["双点失效类别权重"] for row in weight})
    for pair_weight in weights:
        for budget in ("1", "2", "3"):
            for eta in ("0.5", "1.0"):
                group_map = {row["网络ID"]: float(row["相对损失降低率"]) for row in weight if row["双点失效类别权重"] == pair_weight and row["保护预算_节点数"] == budget and row["保护有效性"] == eta and row["策略"] == "贪心群体任务损失保护"}
                single_map = {row["网络ID"]: float(row["相对损失降低率"]) for row in weight if row["双点失效类别权重"] == pair_weight and row["保护预算_节点数"] == budget and row["保护有效性"] == eta and row["策略"] == "单点任务损失保护"}
                common = sorted(group_map.keys() & single_map.keys())
                differences = [group_map[key] - single_map[key] for key in common]
                pairwise_protection.append({
                    "双点失效类别权重": float(pair_weight),
                    "保护预算_节点数": int(budget),
                    "保护有效性": float(eta),
                    "群体法优于单点法比例": sum(value > 1e-10 for value in differences) / len(differences),
                    "两法平局比例": sum(abs(value) <= 1e-10 for value in differences) / len(differences),
                    "平均降损差": statistics.mean(differences),
                    "配对网络数": len(common),
                })

    pairwise_main_protection = []
    for scenario in sorted({row["供给情景"] for row in protection}):
        for budget in ("1", "2", "3"):
            for eta in ("0.5", "1.0"):
                method_maps = {}
                for method in ("贪心群体任务损失保护", "单点任务损失保护", "度中心性保护", "介数中心性保护", "精确最优保护"):
                    method_maps[method] = {
                        row["网络ID"]: float(row["相对损失降低率"])
                        for row in protection
                        if row["供给情景"] == scenario
                        and row["保护预算_节点数"] == budget
                        and row["保护有效性"] == eta
                        and row["策略"] == method
                    }
                group_map = method_maps["贪心群体任务损失保护"]
                for method in ("单点任务损失保护", "度中心性保护", "介数中心性保护", "精确最优保护"):
                    common = sorted(group_map.keys() & method_maps[method].keys())
                    if not common:
                        continue
                    differences = [group_map[key] - method_maps[method][key] for key in common]
                    pairwise_main_protection.append({
                        "供给情景": scenario,
                        "保护预算_节点数": int(budget),
                        "保护有效性": float(eta),
                        "比较策略": method,
                        "群体法优于比较策略比例": sum(value > 1e-10 for value in differences) / len(differences),
                        "两法平局比例": sum(abs(value) <= 1e-10 for value in differences) / len(differences),
                        "平均降损差": statistics.mean(differences),
                        "配对网络数": len(common),
                    })

    paired_sensitivity = []
    paired_topology = []
    for scenario_index, scenario in enumerate(sorted({row["供给情景"] for row in protection})):
        records = paired_differences(protection, scenario)
        if records:
            summary = stratified_bootstrap_ci(list(records.values()), seed=20261121 + scenario_index)
            paired_sensitivity.append({"供给情景": scenario, "配对网络数": len(records), **summary})
        if scenario == "多源冗余（1-of-3）":
            for family in sorted({row["网络族"] for row in records.values()}):
                family_rows = [row for row in records.values() if row["网络族"] == family]
                summary = stratified_bootstrap_ci(family_rows, seed=20261201 + len(paired_topology))
                paired_topology.append({"供给情景": scenario, "网络族": family, "配对网络数": len(family_rows), **summary})

    result = {
        "counts": base["counts"],
        "settings": base["settings"],
        "group_topline": group_topline,
        "protection_topline": protection_topline,
        "pair_weight_topline": weight_topline,
        "synergy_topline": synergy_topline,
        "group_exact_gap": exact_group,
        "pairwise_main_group_protection": pairwise_main_protection,
        "pairwise_group_vs_single": pairwise_protection,
        "paired_bootstrap_group_vs_single": paired_sensitivity,
        "paired_bootstrap_by_generation_mechanism_1of3": paired_topology,
    }
    out_path = DATA / "扩展实验分析结果.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file": str(out_path), "counts": result["counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
