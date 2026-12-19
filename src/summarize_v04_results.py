#!/usr/bin/env python3
"""Summarize the v0.4 synthetic robustness experiments and stratified bootstrap."""
from __future__ import annotations
import csv, json, random, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "generator_extension_v04"
OUT = DATA / "补强实验统计摘要.json"

def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def mean(rows, field):
    return statistics.mean(float(r[field]) for r in rows)

attack = read_csv("密度匹配_群体失效比较.csv")
protection = read_csv("密度匹配_保护策略比较.csv")
exact_protection = read_csv("精确保护_对照.csv")
robustness = read_csv("传播规则与供给门槛稳健性.csv")
scale = read_csv("算法规模对照.csv")

attack_means = {}
for strategy in ("精确最坏组", "群体贪心组", "单点损失排序组"):
    rows = [r for r in attack if r["策略"] == strategy]
    attack_means[strategy] = mean(rows, "任务阶段损失率")

paired = {}
strata = defaultdict(list)
family_meta = {}
for r in protection:
    if r["供给情景"] == "1-of-3" and r["预算"] == "3" and r["保护有效性"] == "1.0":
        paired.setdefault(r["网络ID"], {})[r["策略"]] = float(r["相对损失降低率"])
        family_meta[r["网络ID"]] = (r["生成机制"], str(r["节点数"]))
diffs = {
    network_id: v["群体损失保护贪心"] - v["单点损失保护"]
    for network_id, v in paired.items()
}
for network_id, diff in diffs.items():
    strata[family_meta[network_id]].append(diff)
rng = random.Random(20261121)
boot = []
for _ in range(20_000):
    sample = []
    for values in strata.values():
        sample.extend(rng.choice(values) for _ in values)
    boot.append(statistics.mean(sample) * 100)
boot.sort()
family_summary = []
for family in sorted({key[0] for key in strata}):
    values = [diffs[nid] for nid in diffs if family_meta[nid][0] == family]
    family_summary.append({
        "生成机制": family,
        "网络数": len(values),
        "平均额外降损_百分点": statistics.mean(values) * 100,
        "严格更优比例": sum(v > 1e-12 for v in values) / len(values),
        "并列比例": sum(abs(v) <= 1e-12 for v in values) / len(values),
        "负增益比例": sum(v < -1e-12 for v in values) / len(values),
    })

robust_summary = []
for r in range(1, 5):
    for q in range(1, r + 1):
        for rule in ("OR-any-parent", "MAJ-majority", "AND-all-parents"):
            rows = [x for x in robustness
                    if int(x["供给源数_r"]) == r and int(x["最低门槛_q"]) == q
                    and x["传播规则"] == rule]
            robust_summary.append({
                "供给情景": f"{q}-of-{r}",
                "传播规则": rule,
                "网络数": len(rows),
                "精确最坏损失_%": mean(rows, "精确最坏损失") * 100,
                "群体贪心损失_%": mean(rows, "群体贪心损失") * 100,
                "单点排序损失_%": mean(rows, "单点排序组损失") * 100,
                "贪心距精确值_百分点": mean(rows, "贪心距最优值") * 100,
                "贪心最优比": mean(rows, "贪心最优比"),
                "精确命中率": sum(x["贪心精确命中"] == "True" for x in rows) / len(rows),
            })

scale_k3 = []
for n in ("16", "32", "64"):
    rows = [r for r in scale if r["节点数"] == n and r["失效节点数"] == "3"]
    scale_k3.append({
        "节点数": int(n),
        "样本数": len(rows),
        "组合数": int(rows[0]["组合数"]),
        "贪心精确平均比": mean(rows, "最优比"),
        "精确命中率": sum(r["精确命中"] == "True" for r in rows) / len(rows),
        "平均损失差_百分点": mean(rows, "绝对最优差距") * 100,
        "精确平均秒": mean(rows, "精确枚举秒"),
        "贪心平均秒": mean(rows, "贪心秒"),
    })

exact_protection_summary = {
    "样本数": len(exact_protection),
    "精确命中率": sum(r["精确命中"] == "True" for r in exact_protection) / len(exact_protection),
    "平均绝对差": mean(exact_protection, "绝对差"),
    "最大绝对差": max(float(r["绝对差"]) for r in exact_protection),
}

result = {
    "seed_bootstrap": 20261121,
    "bootstrap_replicates": 20_000,
    "density_matched_attack": {
        "network_count": len({r["网络ID"] for r in attack}),
        "means": attack_means,
        "greedy_minus_single_loss_percentage_points":
            (attack_means["群体贪心组"] - attack_means["单点损失排序组"]) * 100,
        "exact_minus_greedy_percentage_points":
            (attack_means["精确最坏组"] - attack_means["群体贪心组"]) * 100,
    },
    "density_matched_protection": {
        "network_count": len(diffs),
        "average_gain_percentage_points": statistics.mean(diffs.values()) * 100,
        "median_gain_percentage_points": statistics.median(diffs.values()) * 100,
        "strict_win_count": sum(v > 1e-12 for v in diffs.values()),
        "tie_count": sum(abs(v) <= 1e-12 for v in diffs.values()),
        "negative_count": sum(v < -1e-12 for v in diffs.values()),
        "stratified_bootstrap_95_ci_percentage_points": [boot[499], boot[19_499]],
        "family_breakdown": family_summary,
    },
    "propagation_and_supply_grid": {
        "record_count": len(robustness),
        "scenario_count": len(robust_summary),
        "summary": robust_summary,
    },
    "algorithm_scalability_k3": scale_k3,
    "exact_protection_subset": exact_protection_summary,
    "row_counts": {
        "density_matched_attack": len(attack),
        "density_matched_protection": len(protection),
        "exact_protection": len(exact_protection),
        "propagation_supply": len(robustness),
        "algorithm_scalability": len(scale),
    },
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(OUT)
print(json.dumps({
    "attack_means": result["density_matched_attack"],
    "protection": {k:v for k,v in result["density_matched_protection"].items() if k != "family_breakdown"},
    "scale_k3": scale_k3,
    "exact_protection": exact_protection_summary,
    "row_counts": result["row_counts"],
}, ensure_ascii=False))
