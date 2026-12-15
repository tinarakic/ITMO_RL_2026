"""Offline audit of the team's 140 pairs. Optional Excel import requires openpyxl."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from run import LABEL, N_BOOT, OUT, ROOT, check_predictions, compare, key, write

DATA = ROOT / "human_annotations"
JUDGES = ("GPT4", "Claude", "length")


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lines(name):
    return list(map(json.loads, (DATA / name).read_text(encoding="utf-8-sig").splitlines()))


def index(rows, ids):
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows) or result.keys() != ids:
        raise ValueError("Duplicate, missing or unexpected IDs")
    return result


def import_excel(path, data):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    rows = []
    try:
        for name in sorted({r["annotator"] for r in data.values()}):
            for cells in book[name].iter_rows(min_row=2, max_col=8, values_only=True):
                if not any(cells):
                    continue
                item, order, prompt, first, second, tag1, tag2, label = cells
                r = data[item]
                expected = (r["output_1"], r["output_2"])
                tags = ("output_1 (A)", "output_2 (B)")
                if order == "B-first":
                    expected, tags = expected[::-1], tags[::-1]
                # Excel normalizes CRLF. One prompt was translated in the shared sheet.
                if (tag1, tag2) != tags or (first, second) != tuple(
                    s.replace("\r\n", "\n") for s in expected
                ):
                    raise ValueError(f"Answer mismatch: {item}")
                if prompt != r["instruction"] and (item, r["instruction"], prompt) != (
                    "ALP-0002", "How do I know if my house has a water leak?",
                    "Как узнать, есть ли в моем доме протечка воды?",
                ):
                    raise ValueError(f"Prompt mismatch: {item}")
                rows.append(dict(id=item, annotator=name, order=order, label=label))
    finally:
        book.close()
    return rows


def load(excel=None):
    pairs = lines("own_increment.jsonl")
    data = index(pairs, {f"ALP-{i:04d}" for i in range(1, 141)})
    if len(set(map(key, pairs))) != len(pairs):
        raise ValueError("Duplicate pair")
    assignments = index(read("annotations_assignment.csv"), data.keys())
    if Counter(r["annotator"] for r in assignments.values()) != {
        f"A{i}": 28 for i in range(1, 6)
    }:
        raise ValueError("Expected 28 pairs per annotator")
    for r in pairs:
        r.update(assignments[r["id"]])
        a, b = len(r["output_1"]), len(r["output_2"])
        r.update(len_A=a, len_B=b, identical=r["output_1"] == r["output_2"],
                 length="A" if a > b else "B" if b > a else "TIE")
    # The baseline notebook uses zero-based row indices, not ALP identifiers.
    check_predictions({str(i): r for i, r in enumerate(pairs)},
                      read("own_increment_length_baseline.csv"), "length")
    predictions = lines("scorer.jsonl")
    if len(predictions) != 2 * len(pairs):
        raise ValueError("Unexpected prediction count")
    for judge in JUDGES[:2]:
        subset = [r for r in predictions if r["scorer"] == judge.lower()]
        for item, pred in index(subset, data.keys()).items():
            if pred["preference_raw"] not in (0, 1, 2):
                raise ValueError(item)
            data[item][judge] = LABEL[pred["preference_raw"]]
        check_predictions(data, subset, judge)

    votes = import_excel(excel, data) if excel else read("annotations.csv")
    for item, vote in index(votes, data.keys()).items():
        if (vote["label"] not in LABEL or vote["order"] not in ("A-first", "B-first")
                or any(vote[k] != v for k, v in assignments[item].items())):
            raise ValueError(f"Invalid annotation: {item}")
        data[item]["human"] = vote["label"]
    if excel:
        with (DATA / "annotations.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "annotator", "order", "label"],
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(votes, key=lambda v: v["id"]))
    return pairs


def slices(rows):
    yield "all", rows
    yield "original_prompt", [r for r in rows if r["id"] != "ALP-0002"]
    for field in ("category", "order", "annotator", "identical", "human"):
        for value in sorted({r[field] for r in rows}):
            yield f"{field}={value}", [r for r in rows if r[field] == value]
    for same in (True, False):
        yield f"judges_agree={same}", [r for r in rows if (r["GPT4"] == r["Claude"]) == same]
    for longer in (True, False):
        yield f"human_prefers_longer={longer}", [
            r for r in rows if "TIE" not in (r["length"], r["human"])
            and (r["length"] == r["human"]) == longer
        ]


def paired(rows, left, right):
    groups = defaultdict(list)
    for r in rows:
        groups[r["instruction"]].append(
            int(r[left] == r["human"]) - int(r[right] == r["human"])
        )
    counts = np.array([(sum(values), len(values)) for values in groups.values()])
    n = len(counts)
    delta, size = counts[np.random.default_rng(42).integers(n, size=(N_BOOT, n))].sum(1).T
    lo, hi = np.quantile(delta / size, [0.025, 0.975])
    diff = [x for values in groups.values() for x in values]
    return dict(left=left, right=right, left_only=diff.count(1), right_only=diff.count(-1),
                agreement_delta=sum(diff) / len(rows), low=lo, high=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel", help="Validate workbook and replace human_annotations/annotations.csv")
    rows = load(parser.parse_args().excel)
    OUT.mkdir(exist_ok=True)
    fields = ("id", "category", "annotator", "order", "len_A", "len_B", "identical",
              "human", *JUDGES)
    write("increment_pairs", [{k: r[k] for k in fields} for r in rows])
    orders = []
    for order in ("A-first", "B-first"):
        votes = Counter(r["human"] for r in rows if r["order"] == order)
        orders.append(dict(order=order, n=sum(votes.values()), first=votes[order[0]],
                           A=votes["A"], B=votes["B"], TIE=votes["TIE"]))
    write("increment_order", orders)
    metrics = []
    comparisons = [(j, "human") for j in JUDGES] + [("GPT4", "Claude")]
    for scope, subset in slices(rows):
        if not subset:
            continue
        for left, right in comparisons:
            m = compare(subset, left, right, scope)
            m.update(matches=len(subset) - m["differences"],
                     agreement_low=1 - m["disagreement_high"],
                     agreement_high=1 - m["disagreement_low"])
            m["agreement"] = m["matches"] / len(subset)
            metrics.append(m)
            if scope == "all":
                print(left, right, m["matches"], "/", len(subset), "kappa", round(m["kappa"], 3))
    write("increment_metrics", metrics)
    write("increment_paired", [paired(rows, a, b) for a, b in combinations(JUDGES, 2)])


if __name__ == "__main__":
    main()
