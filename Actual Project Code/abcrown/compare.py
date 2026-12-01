"""Merge ERAN and alpha-beta-CROWN results and summarize them.

Usage:
  python compare.py --eran results/results_eran.csv --abcrown results/results_abcrown.csv --out results

Writes:
  all_results.csv   every row from both tools
  best_method.csv   one row per (image, eps): result and time of every method,
                    plus the fastest method that gave a definite answer.
                    This is the label the selector should learn to predict.
  summary.md        tables for the report
Images that ERAN marks as misclassified are dropped, since ERAN never analyzes them.
"""
import argparse
import csv
import os
import statistics
from collections import defaultdict

DEFINITE = ("verified", "falsified")


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eran", required=True)
    ap.add_argument("--abcrown", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load(args.eran) + load(args.abcrown)
    misclassified = {r["image"] for r in rows if r["result"] == "misclassified"}
    rows = [r for r in rows if r["image"] not in misclassified]
    for r in rows:
        r["eps"] = f"{float(r['eps']):g}"
        r["time_s"] = float(r["time_s"])

    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    eps_values = sorted({r["eps"] for r in rows}, key=float)

    with open(os.path.join(args.out, "all_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_query = defaultdict(dict)
    labels = {}
    for r in rows:
        key = (int(r["image"]), r["eps"])
        by_query[key][r["method"]] = r
        labels[r["image"]] = r["label"]

    best_rows = []
    for (img, eps), res in sorted(by_query.items(), key=lambda kv: (float(kv[0][1]), kv[0][0])):
        definite = [(res[m]["time_s"], m) for m in methods if m in res and res[m]["result"] in DEFINITE]
        best = min(definite) if definite else (None, "none")
        row = {"image": img, "label": labels[str(img)], "eps": eps,
               "best_method": best[1], "best_time_s": "" if best[0] is None else fmt(best[0]),
               "answer": res[best[1]]["result"] if best[1] != "none" else "unknown"}
        for m in methods:
            row[f"{m}_result"] = res[m]["result"] if m in res else "missing"
            row[f"{m}_time_s"] = fmt(res[m]["time_s"]) if m in res else ""
        best_rows.append(row)

    with open(os.path.join(args.out, "best_method.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(best_rows[0].keys()))
        w.writeheader()
        w.writerows(best_rows)

    lines = ["# ERAN vs alpha-beta-CROWN on mnist_relu_3_50", ""]
    n_img = len({k[0] for k in by_query})
    lines.append(f"{n_img} correctly classified MNIST test images "
                 f"({len(misclassified)} misclassified images dropped), "
                 f"eps = {', '.join(eps_values)}, {len(by_query)} queries in total.")
    lines.append("Times are analysis time per query in seconds, without tool startup.")
    lines.append("")

    lines.append("## Results per method and epsilon")
    lines.append("")
    lines.append("| method | eps | verified | falsified | unknown/timeout | mean time (s) | median time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in methods:
        for e in eps_values:
            rs = [r for r in rows if r["method"] == m and r["eps"] == e]
            if not rs:
                continue
            ver = sum(r["result"] == "verified" for r in rs)
            fal = sum(r["result"] == "falsified" for r in rs)
            unk = len(rs) - ver - fal
            ts = [r["time_s"] for r in rs]
            lines.append(f"| {m} | {e} | {ver} | {fal} | {unk} | {fmt(statistics.mean(ts))} | "
                         f"{fmt(statistics.median(ts))} |")
    lines.append("")

    unsolved = {(b["image"], b["eps"]) for b in best_rows if b["best_method"] == "none"}

    def strategy_row(name, per_query):
        # per_query: dict (image, eps) -> (answered: bool, time_s)
        answered = sum(a for a, _ in per_query.values())
        total = sum(t for _, t in per_query.values())
        solvable = sum(t for k, (_, t) in per_query.items() if k not in unsolved)
        return f"| {name} | {answered} / {len(per_query)} | {fmt(total)} | {fmt(solvable)} |"

    lines.append("## Totals over all queries")
    lines.append("")
    lines.append(f"{len(unsolved)} queries got no answer from any method. The last column leaves them out.")
    lines.append("")
    lines.append("| strategy | answered (verified + falsified) | total time (s) | time without unanswered queries (s) |")
    lines.append("|---|---|---|---|")
    for m in methods:
        pq = {k: (res[m]["result"] in DEFINITE, res[m]["time_s"]) for k, res in by_query.items() if m in res}
        lines.append(strategy_row(f"only {m}", pq))
    if "deeppoly" in methods and "abcrown" in methods:
        pq = {}
        for k, res in by_query.items():
            dp, ab = res["deeppoly"], res["abcrown"]
            if dp["result"] in DEFINITE:
                pq[k] = (True, dp["time_s"])
            else:
                pq[k] = (ab["result"] in DEFINITE, dp["time_s"] + ab["time_s"])
        lines.append(strategy_row("deeppoly, then abcrown if unknown", pq))
    pq = {}
    for b in best_rows:
        k = (b["image"], b["eps"])
        res = by_query[k]
        if b["best_method"] != "none":
            pq[k] = (True, res[b["best_method"]]["time_s"])
        else:
            pq[k] = (False, min(res[m]["time_s"] for m in methods if m in res))
    lines.append(strategy_row("perfect selector (fastest answering method per query)", pq))
    lines.append("")

    lines.append("## Fastest method per query (selector labels)")
    lines.append("")
    lines.append("| eps | " + " | ".join(methods) + " | none |")
    lines.append("|---|" + "---|" * (len(methods) + 1))
    for e in eps_values:
        bs = [b for b in best_rows if b["eps"] == e]
        counts = [sum(b["best_method"] == m for b in bs) for m in methods]
        none = sum(b["best_method"] == "none" for b in bs)
        lines.append(f"| {e} | " + " | ".join(map(str, counts)) + f" | {none} |")
    lines.append("")

    if "deeppoly" in methods and "abcrown" in methods:
        rescued = [b for b in best_rows
                   if b["deeppoly_result"] not in DEFINITE and b["abcrown_result"] in DEFINITE]
        lines.append(f"alpha-beta-CROWN answered {len(rescued)} queries where DeepPoly returned unknown "
                     f"({sum(b['abcrown_result'] == 'verified' for b in rescued)} verified, "
                     f"{sum(b['abcrown_result'] == 'falsified' for b in rescued)} falsified).")
        lines.append("")

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
