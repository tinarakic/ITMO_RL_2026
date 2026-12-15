import csv
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results"
CACHE = ROOT / "analysis/cache"
URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/2edc6fad8be6b14ea7230aabfd08188da6b8b814/alpaca_eval_annotations_"
HASH = {
    "claude": "386139e0a5104d8b79c758e0c544353c95bfde452c1d07d30f3b2d2629c3d73a",
    "alpaca_eval_gpt4": "e73710ff283d5b8f42fe176db791c8a4f4c6eea9641ccbc6117667110848538c",
}
LABEL = ["TIE", "A", "B"]
KEY = ["instruction", "output_1", "output_2", "generator_1", "generator_2"]
N_BOOT = 5000


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return tuple(row[k] for k in KEY)


def source(name):
    path = CACHE / (name + ".json")
    CACHE.mkdir(exist_ok=True)
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL + path.name, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASH[name]:
        raise ValueError(f"Unexpected checksum: {path}")
    if not path.exists():
        path.write_bytes(data)
    rows = json.loads(data)
    if len(set(map(key, rows))) != len(rows):
        raise ValueError("Duplicate pair")
    return rows


def categorize(instruction: str) -> str:
    t = instruction.lower()
    if any(
        k in t
        for k in [
            "code",
            "function",
            "python",
            "program",
            "bug",
            "sql",
            "javascript",
            "compile",
        ]
    ):
        return "coding"
    if any(
        k in t
        for k in [
            "math",
            "calculate",
            "equation",
            "solve",
            "sum",
            "probability",
            "integral",
        ]
    ):
        return "math_reasoning"
    if any(
        k in t
        for k in [
            "write a story",
            "poem",
            "essay",
            "slogan",
            "script",
            "dialogue",
            "roleplay",
            "act as",
        ]
    ):
        return "creative_writing"
    if any(
        k in t
        for k in ["how do i", "how to", "steps", "recipe", "instructions for", "guide"]
    ):
        return "advice_howto"
    if any(
        k in t
        for k in ["list", "ideas", "brainstorm", "name some", "examples of", "suggest"]
    ):
        return "brainstorming_list"
    if t.startswith(("what", "why", "explain", "who", "when")):
        return "factual_qa"
    return "other"


def prepare():
    gpt = {key(r): r["preference"] for r in source("alpaca_eval_gpt4")}
    claude = source("claude")
    if set(gpt) != set(map(key, claude)):
        raise ValueError("Pair sets differ")
    rows = []
    for i, r in enumerate(claude):
        a, b = gpt[key(r)], r["preference"]
        if a is None or b is None:
            continue
        if a not in range(3) or b not in range(3):
            raise ValueError("Invalid preference")
        x, y = len(r["output_1"]), len(r["output_2"])
        rows.append(
            dict(
                r,
                category=categorize(r["instruction"]),
                id=i,
                GPT4=LABEL[int(a)],
                Claude=LABEL[int(b)],
                length="A" if x > y else "B" if x < y else "TIE",
                identical=r["output_1"] == r["output_2"],
                len_A=x,
                len_B=y,
            )
        )
    return rows


def scores(m):
    p = m.reshape(-1, 3, 3) / m.sum(axis=1)[:, None, None]
    agree = p.trace(axis1=1, axis2=2)
    expected = (p.sum(1) * p.sum(2)).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(expected < 1 - 1e-12, (agree - expected) / (1 - expected), np.nan)
    return np.column_stack([1 - agree, k])


def compare(rows, left, right, scope):
    if not rows:
        raise ValueError(f"Empty comparison: {scope}")
    groups = defaultdict(lambda: np.zeros(9, dtype=int))
    for r in rows:
        groups[r["instruction"]][3 * LABEL.index(r[left]) + LABEL.index(r[right])] += 1
    counts = np.array(list(groups.values()))
    n = len(counts)
    point = scores(counts.sum(0, keepdims=True))[0]
    rng = np.random.default_rng(42)
    draws = np.vstack(
        [
            scores(counts[rng.integers(n, size=(100, n))].sum(1))
            for _ in range(N_BOOT // 100)
        ]
    )
    result = {
        "scope": scope,
        "left": left,
        "right": right,
        "pairs": len(rows),
        "instructions": n,
        "differences": sum(r[left] != r[right] for r in rows),
    }
    for j, metric in enumerate(["disagreement", "kappa"]):
        valid = draws[np.isfinite(draws[:, j]), j]
        lo, hi = (
            np.quantile(valid, [0.025, 0.975])
            if len(valid) and n > 1
            else (np.nan, np.nan)
        )
        result.update(
            {
                metric: point[j],
                metric + "_low": lo,
                metric + "_high": hi,
                metric + "_valid": len(valid),
            }
        )
    return result


def probes(rows, scope):
    result = []
    for judge in ("GPT4", "Claude"):
        for label, subset, field in [
            ("longer", [r for r in rows if r["length"] != "TIE"], "length"),
            ("output_1", rows, None),
        ]:
            hits = sum(r[judge] == (r[field] if field else "A") for r in subset)
            result.append(
                {
                    "scope": scope,
                    "judge": judge,
                    "probe": label,
                    "n": len(subset),
                    "hits": hits,
                    "share": hits / len(subset) if subset else None,
                }
            )
    return result


def check_predictions(data, predictions, field):
    seen = set()
    for r in predictions:
        item = r["id"]
        if item in seen or item not in data or data[item][field] != r["verdict"]:
            raise ValueError(f"{field}: invalid prediction for {item}")
        seen.add(item)
    if seen != data.keys():
        raise ValueError(
            f"{field}: missing predictions for {sorted(data.keys() - seen)}"
        )


def audit(rows, folder=ROOT / "audit"):
    by_key = {key(r): r for r in rows}

    def lines(name):
        return [
            json.loads(x)
            for x in (folder / name).read_text(encoding="utf-8-sig").splitlines()
            if x.strip()
        ]

    def read(name):
        with (folder / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    data = {}
    for r in lines("slice.jsonl"):
        item = r["id"]
        pair = by_key[key(r)]
        if item in data or pair["category"] != r["category"]:
            raise ValueError(f"Invalid slice entry: {item}")
        data[item] = dict(pair, group=r["group"], votes={})
    check_predictions(data, read("baseline_predictions.csv"), "length")
    scorers = lines("scorer.jsonl")
    if {r["scorer"] for r in scorers} != {"gpt4", "claude"}:
        raise ValueError("Expected gpt4 and claude")
    for judge in ("GPT4", "Claude"):
        check_predictions(
            data, (r for r in scorers if r["scorer"] == judge.lower()), judge
        )
    annotations = read("annotations.csv")
    order_stats = []
    for order in ["A-first", "B-first"]:
        subset = [r for r in annotations if r["order"] == order]
        order_stats.append(
            dict(
                order=order,
                n=len(subset),
                first=sum(r["label"] == order[0] for r in subset),
                **{label: sum(r["label"] == label for r in subset) for label in LABEL},
            )
        )
    for r in annotations:
        votes = data[r["id"]]["votes"]
        if (
            r["annotator"] in votes
            or r["label"] not in LABEL
            or r["order"] not in {"A-first", "B-first"}
        ):
            raise ValueError(r["id"])
        votes[r["annotator"]] = r["label"]
    core = [r for r in data.values() if r["group"] == "core"]
    pairs, majority = [], []
    for r in core:
        votes = r["votes"]
        if set(votes) != {"A1", "A2", "A3", "A4"}:
            raise ValueError(f"Incomplete core votes for pair {r['id']}")
        for x, y in combinations(sorted(votes), 2):
            pairs.append(
                {
                    "instruction": r["instruction"],
                    "human1": votes[x],
                    "human2": votes[y],
                }
            )
        label, count = Counter(votes.values()).most_common(1)[0]
        if count >= 3:
            majority.append(dict(r, majority=label))

    metrics = [compare(pairs, "human1", "human2", "core_pooled")]
    for field in ("kappa", "kappa_low", "kappa_high", "kappa_valid"):
        metrics[0][field] = None
    shared = [dict(r, **r["votes"]) for r in core]
    for x, y in combinations(sorted(core[0]["votes"]), 2):
        metrics.append(compare(shared, x, y, "core"))
    if majority:
        metrics.extend(
            compare(majority, judge, "majority", "core_majority")
            for judge in ["GPT4", "Claude", "length"]
        )
    return list(data.values()), metrics, order_stats


def charts(categories, generators, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "text.color": "#192f46",
            "ytick.color": "#192f46",
            "xtick.color": "#43586b",
        }
    )
    blue, teal = "#25589e", "#008273"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    names = {
        "other": "Прочее",
        "coding": "Код",
        "factual_qa": "Факты",
        "creative_writing": "Творческие",
        "brainstorming_list": "Идеи и списки",
        "advice_howto": "Советы",
        "math_reasoning": "Математика",
    }
    y = np.arange(len(categories))
    values = [r["instructions"] for r in categories]
    a.barh(y, values, color=blue, height=0.55)
    a.set_yticks(y, [names[r["scope"]] for r in categories])
    a.bar_label(a.containers[0], padding=5)
    a.set_xlim(0, max(values) * 1.16)
    a.set_title("Уникальные инструкции", loc="left", pad=16)
    for i, r in enumerate(categories):
        lo, mid, hi = [100 * r["disagreement" + s] for s in ["_low", "", "_high"]]
        b.plot([lo, hi], [i, i], lw=3, color="#9acac4")
        b.scatter(mid, i, s=65, color=teal, zorder=3)
        b.text(hi + 0.7, i, f"{mid:.1f}%", va="center")
    b.set_yticks([])
    b.set_xlim(0, 45)
    b.set_title("Расхождения судей, % (95% ДИ)", loc="left", pad=16)
    for ax in (a, b):
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
    fig.savefig(OUT / "categories.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    for i, r in enumerate(generators):
        x, y = r["GPT4_win"] * 100, r["Claude_win"] * 100
        ax.plot([x, y], [i, i], lw=2, color="#aebed1")
        for val, c, label, marker in [
            (x, blue, "GPT-4", "o"),
            (y, teal, "Claude", "D"),
        ]:
            ax.scatter(
                val,
                i,
                s=65,
                color=c,
                marker=marker,
                label=label if i == 0 else None,
                zorder=3,
            )
    ax.set_yticks(range(len(generators)), [g["model"] for g in generators])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.axvline(50, ls="--", color="#8899aa", lw=1)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(
        "Как часто судьи выбирали ответ модели вместо text_davinci_003",
        loc="left",
        pad=16,
    )
    ax.set_xlabel("Доля побед среди пар с разными текстами, %")
    fig.savefig(OUT / "generators.png", dpi=180)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for field, c in [("A", blue), ("B", teal)]:
        lengths = sorted(r["len_" + field] for r in rows)
        a.step(
            lengths,
            100 * np.arange(1, len(rows) + 1) / len(rows),
            where="post",
            color=c,
            lw=2,
            label=field,
        )
    a.set_xscale("symlog", linthresh=100)
    a.set_xticks(
        [0, 100, 300, 1000, 3000, 10000],
        ["0", "100", "300", "1 000", "3 000", "10 000"],
    )
    a.set_xlabel("Длина в символах")
    a.set_ylabel("Доля ответов, %")
    a.set_title("Ответы не длиннее указанного значения", loc="left")
    a.grid(alpha=0.18)
    a.legend(frameon=False, loc="lower right")
    x = 0
    for label, c in [("A", blue), ("B", teal), ("TIE", "#576579")]:
        v = np.array(
            [
                100 * sum(r[j] == label for r in rows) / len(rows)
                for j in ["GPT4", "Claude"]
            ]
        )
        bars = b.barh([0, 1], v, left=x, color=c, height=0.55, label=label)
        b.bar_label(bars, fmt="%.1f", label_type="center", color="white", fontsize=10)
        x = x + v
    b.set_yticks([0, 1], ["GPT-4", "Claude"])
    b.set_title("Распределение решений, %", loc="left")
    b.set_xlim(0, 100)
    b.legend(ncols=3, loc="center", frameon=False)
    fig.savefig(OUT / "responses.png", dpi=180)
    plt.close(fig)


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    rows = prepare()
    unique = [r for r in rows if not r["identical"]]
    sample, human, orders = audit(rows)
    write("human_order", orders)
    categories, metrics, stats = [], [], []
    for name, group in [("all", rows), ("distinct", unique), ("audit", sample)]:
        for left, right in combinations(["GPT4", "Claude", "length"], 2):
            metrics.append(compare(group, left, right, name))
        stats.extend(probes(group, name))
    for cat in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == cat]
        categories.append(compare(group, "GPT4", "Claude", cat))
    categories.sort(key=lambda r: -r["disagreement"])
    write("metrics", metrics + categories + human)
    write("probes", stats)
    write(
        "pairs",
        [
            {
                k: r[k]
                for k in [
                    "id",
                    "category",
                    "generator_1",
                    "generator_2",
                    "len_A",
                    "len_B",
                    "identical",
                    "GPT4",
                    "Claude",
                    "length",
                ]
            }
            for r in rows
        ],
    )
    distribution = []
    for cat in ["all"] + [c["scope"] for c in categories]:
        group = [r for r in rows if cat == "all" or r["category"] == cat]
        record = {
            "category": cat,
            "instructions": len({r["instruction"] for r in group}),
            "pairs": len(group),
        }
        for judge in ["GPT4", "Claude"]:
            record.update(
                {
                    judge + "_" + label: sum(r[judge] == label for r in group)
                    for label in LABEL
                }
            )
        for side in ["A", "B"]:
            lengths = [r["len_" + side] for r in group]
            record.update(
                {
                    side + "_p" + str(q): np.percentile(lengths, q)
                    for q in [25, 50, 75, 95]
                }
            )
        distribution.append(record)
    write("distribution", distribution)
    generators = []
    for model in sorted({r["generator_2"] for r in unique}):
        group = [r for r in unique if r["generator_2"] == model]
        item = {"model": model, "n": len(group)}
        for judge in ["GPT4", "Claude"]:
            item[judge + "_win"] = sum(r[judge] == "B" for r in group) / len(group)
        generators.append(item)
    generators.sort(key=lambda r: -r["GPT4_win"] - r["Claude_win"])
    write("generators", generators)
    charts(categories, generators, rows)


if __name__ == "__main__":
    main()
