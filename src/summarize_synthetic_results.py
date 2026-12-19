#!/usr/bin/env python3
"""Create concise aggregate findings from the synthetic experiment CSVs."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sd": statistics.pstdev(values)}


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "data"
    inv = read_csv(data_dir / "网络实例清单.csv")
    group = read_csv(data_dir / "群体失效策略比较.csv")
    protection = read_csv(data_dir / "保护策略比较.csv")

    out: dict = {"counts": {"networks": len(inv), "group_rows": len(group), "protection_rows": len(protection)}}
    baseline = [float(row["等类别综合基准损失"]) for row in inv]
    out["baseline"] = {**mean_sd(baseline), "min": min(baseline), "max": max(baseline)}

    out["failure_by_group_size"] = {}
    for size in ("1", "2", "3"):
        out["failure_by_group_size"][size] = {}
        for method in sorted({row["策略"] for row in group}):
            values = [float(row["任务服务需求损失率"]) for row in group if row["失效节点数"] == size and row["策略"] == method]
            out["failure_by_group_size"][size][method] = mean_sd(values)

    out["group_exact_attack_gap"] = {}
    for size in ("1", "2", "3"):
        rows = [row for row in group if row["失效节点数"] == size and row["策略"] == "贪心群体任务损失组"]
        gaps = [float(row["距精确最坏组差距"]) for row in rows]
        exact = [float(row["精确最坏组损失"]) for row in rows]
        out["group_exact_attack_gap"][size] = {
            "mean_absolute_gap": statistics.mean(gaps),
            "mean_relative_gap": statistics.mean(gap / worst if worst else 0.0 for gap, worst in zip(gaps, exact)),
            "exact_match_share": sum(gap <= 1e-10 for gap in gaps) / len(gaps),
        }

    out["protection_by_effectiveness_budget"] = {}
    for effectiveness in ("0.5", "1.0"):
        for budget in ("1", "2", "3"):
            key = f"eta_{effectiveness}_budget_{budget}"
            out["protection_by_effectiveness_budget"][key] = {}
            for method in sorted({row["策略"] for row in protection}):
                rows = [row for row in protection if row["保护有效性"] == effectiveness and row["保护预算_节点数"] == budget and row["策略"] == method]
                if not rows:
                    continue
                values = [float(row["相对损失降低率"]) for row in rows]
                out["protection_by_effectiveness_budget"][key][method] = {
                    **mean_sd(values),
                    "mean_residual_loss": statistics.mean(float(row["等类别综合损失"]) for row in rows),
                    "n": len(rows),
                }

    out["paired_group_protection_advantage"] = {}
    comparisons = ("度中心性保护", "介数中心性保护", "单点任务损失保护", "精确最优保护")
    for effectiveness in ("0.5", "1.0"):
        for budget in ("1", "2", "3"):
            key = f"eta_{effectiveness}_budget_{budget}"
            greedy = {
                row["网络ID"]: float(row["相对损失降低率"])
                for row in protection
                if row["保护有效性"] == effectiveness and row["保护预算_节点数"] == budget and row["策略"] == "贪心群体任务损失保护"
            }
            out["paired_group_protection_advantage"][key] = {}
            for method in comparisons:
                comparator = {
                    row["网络ID"]: float(row["相对损失降低率"])
                    for row in protection
                    if row["保护有效性"] == effectiveness and row["保护预算_节点数"] == budget and row["策略"] == method
                }
                common = sorted(greedy.keys() & comparator.keys())
                if not common:
                    continue
                differences = [greedy[network_id] - comparator[network_id] for network_id in common]
                out["paired_group_protection_advantage"][key][method] = {
                    "mean_difference": statistics.mean(differences),
                    "share_strictly_better": sum(value > 1e-10 for value in differences) / len(differences),
                    "share_tied": sum(abs(value) <= 1e-10 for value in differences) / len(differences),
                    "n": len(common),
                }

    out["exact_protection_paired_n16"] = {}
    for effectiveness in ("0.5", "1.0"):
        for budget in ("1", "2", "3"):
            key = f"eta_{effectiveness}_budget_{budget}"
            rows = [row for row in protection if row["节点数"] == "16" and row["保护有效性"] == effectiveness and row["保护预算_节点数"] == budget]
            by_strategy = {method: {row["网络ID"]: float(row["相对损失降低率"]) for row in rows if row["策略"] == method} for method in ("贪心群体任务损失保护", "精确最优保护")}
            differences = [by_strategy["精确最优保护"][network_id] - value for network_id, value in by_strategy["贪心群体任务损失保护"].items()]
            out["exact_protection_paired_n16"][key] = {
                "mean_exact_advantage": statistics.mean(differences),
                "greedy_equal_share": sum(abs(value) <= 1e-10 for value in differences) / len(differences),
                "n": len(differences),
            }

    out["failure_family_group_size_3"] = {}
    out["protection_family_eta_1_budget_3"] = {}
    families = sorted({row["网络族"] for row in group})
    for family in families:
        out["failure_family_group_size_3"][family] = {}
        for method in ("随机组平均", "度中心性组", "介数中心性组", "单点任务损失组", "贪心群体任务损失组", "精确最坏群体"):
            values = [float(row["任务服务需求损失率"]) for row in group if row["网络族"] == family and row["失效节点数"] == "3" and row["策略"] == method]
            out["failure_family_group_size_3"][family][method] = statistics.mean(values)
        out["protection_family_eta_1_budget_3"][family] = {}
        for method in ("随机保护", "度中心性保护", "介数中心性保护", "单点任务损失保护", "贪心群体任务损失保护"):
            values = [float(row["相对损失降低率"]) for row in protection if row["网络族"] == family and row["保护有效性"] == "1.0" and row["保护预算_节点数"] == "3" and row["策略"] == method]
            out["protection_family_eta_1_budget_3"][family][method] = statistics.mean(values)

    out["overlap_eta_1_budget_3"] = {}
    for overlap in ("高", "低"):
        out["overlap_eta_1_budget_3"][overlap] = {}
        for method in ("随机保护", "度中心性保护", "介数中心性保护", "单点任务损失保护", "贪心群体任务损失保护"):
            values = [float(row["相对损失降低率"]) for row in protection if row["任务重叠"] == overlap and row["保护有效性"] == "1.0" and row["保护预算_节点数"] == "3" and row["策略"] == method]
            out["overlap_eta_1_budget_3"][overlap][method] = statistics.mean(values)

    output = data_dir / "结果汇总指标.json"
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary_file": str(output), "counts": out["counts"], "baseline": out["baseline"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
