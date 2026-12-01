"""Run ERAN on the same images and epsilons as run_abcrown.py and save a csv
with the same columns, so both tools can be compared row by row.

ERAN is called once per (domain, eps) with --num_tests N, and the per-image
lines it prints are parsed:
  "img 3 Verified 0"                         -> verified
  "img 3 Verified as Safe using MILP 0"      -> verified
  "img 3 Verified unsafe against label ..."  -> falsified
  "img 3 Failed..."                          -> unknown
  "img 3 not considered, incorrectly classified" -> misclassified
time_s is the per-image time ERAN prints on the "progress:" line (no startup).

Usage (from anywhere, with the python ERAN runs on):
  python run_eran.py --eran /path/to/ERAN/tf_verify --onnx mnist_relu_3_50.onnx \
      --csv mnist_test.csv --n 100 --eps 0.01 0.03 0.05 \
      --domains deepzono deeppoly refinezono --out results/results_eran.csv
Add refinepoly to --domains only if you have a full Gurobi license.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

IMG_RE = re.compile(r"^img (\d+) (.*)$")
PROG_RE = re.compile(r"^progress: \d+/\d+.*time: ([0-9.]+);")


def classify(status):
    if status.startswith("Verified unsafe"):
        return "falsified"
    if status.startswith("Verified"):
        return "verified"
    if status.startswith("not considered"):
        return "misclassified"
    if status.startswith("Failed"):
        return "unknown"
    return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eran", required=True, help="path to ERAN's tf_verify folder")
    ap.add_argument("--python", default=sys.executable, help="python that has ERAN's deps")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--csv", required=True, help="ERAN's mnist_test.csv (for the labels)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--eps", type=float, nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=["deepzono", "deeppoly", "refinezono"])
    ap.add_argument("--timeout", type=float, default=60,
                    help="passed to ERAN as timeout_final_lp / timeout_final_milp")
    ap.add_argument("--out", default="results_eran.csv")
    ap.add_argument("--logs", default="eran_logs")
    args = ap.parse_args()

    os.makedirs(args.logs, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    net = os.path.basename(args.onnx).replace(".onnx", "")
    labels = {}
    with open(args.csv) as f:
        for i, row in enumerate(csv.reader(f)):
            if row:
                labels[i] = int(float(row[0]))

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done.add((r["method"], r["eps"]))
    new_file = not os.path.exists(args.out)
    out = open(args.out, "a", newline="")
    w = csv.writer(out)
    if new_file:
        w.writerow(["tool", "method", "net", "image", "label", "eps", "result", "time_s", "wall_s"])

    for domain in args.domains:
        for eps in args.eps:
            if (domain, str(eps)) in done:
                print(f"skip {domain} eps {eps} (already in {args.out})")
                continue
            cmd = [args.python, ".", "--netname", os.path.abspath(args.onnx),
                   "--dataset", "mnist", "--domain", domain, "--epsilon", str(eps),
                   "--num_tests", str(args.n),
                   "--timeout_final_lp", str(args.timeout),
                   "--timeout_final_milp", str(args.timeout)]
            start = time.time()
            proc = subprocess.run(cmd, cwd=args.eran, capture_output=True, text=True)
            wall = time.time() - start
            text = proc.stdout + proc.stderr
            with open(os.path.join(args.logs, f"{domain}_eps{eps}.log"), "w") as lf:
                lf.write(text)

            rows, pending = [], None
            for line in text.splitlines():
                m = IMG_RE.match(line.strip())
                if m:
                    pending = (int(m.group(1)), classify(m.group(2)))
                    continue
                p = PROG_RE.match(line.strip())
                if p and pending is not None:
                    img, result = pending
                    rows.append(["eran", domain, net, img, labels.get(img, ""), eps,
                                 result, p.group(1), ""])
                    pending = None
            if proc.returncode != 0:
                print(f"WARNING: ERAN exited with code {proc.returncode} on {domain} eps {eps}, "
                      f"see {args.logs}/{domain}_eps{eps}.log")
            w.writerows(rows)
            out.flush()
            ver = sum(r[6] == "verified" for r in rows)
            print(f"{domain} eps {eps}: {len(rows)} images, {ver} verified ({wall:.1f}s total)")

    out.close()
    print(f"done, results in {args.out}")


if __name__ == "__main__":
    main()
