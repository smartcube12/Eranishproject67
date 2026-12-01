"""Run alpha-beta-CROWN on every spec in instances.csv and save results to a csv.

Run it with the python from the alpha-beta-CROWN venv, from this folder:
  /path/to/alpha-beta-CROWN/.venv/bin/python run_abcrown.py \
      --abcrown /path/to/alpha-beta-CROWN/complete_verifier \
      --config abcrown_cpu.yaml --onnx nets/mnist_relu_3_50.onnx \
      --instances vnnlib/instances.csv --timeout 60 --out results/results_abcrown.csv

result column:
  verified  = alpha-beta-CROWN proved the image is robust (unsat)
  falsified = it found a counterexample, so the image is NOT robust (sat)
  unknown   = it gave up without an answer
  timeout   = it hit the timeout
time_s is the analysis time alpha-beta-CROWN reports (no python/torch startup).
wall_s is the full time of the call, startup included.
If the script stops, run it again with the same --out and it skips what is done.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

RESULT_MAP = {"unsat": "verified", "safe": "verified",
              "sat": "falsified", "unsafe": "falsified",
              "unknown": "unknown", "timeout": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abcrown", required=True, help="path to alpha-beta-CROWN/complete_verifier")
    ap.add_argument("--config", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--out", default="results_abcrown.csv")
    ap.add_argument("--logs", default="abcrown_logs")
    args = ap.parse_args()

    os.makedirs(args.logs, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    net = os.path.basename(args.onnx).replace(".onnx", "")

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done.add((r["image"], r["eps"]))
    new_file = not os.path.exists(args.out)
    out = open(args.out, "a", newline="")
    w = csv.writer(out)
    if new_file:
        w.writerow(["tool", "method", "net", "image", "label", "eps", "result", "time_s", "wall_s"])

    with open(args.instances) as f:
        instances = list(csv.DictReader(f))

    for k, inst in enumerate(instances, 1):
        key = (inst["image"], inst["eps"])
        if key in done:
            continue
        log_path = os.path.join(args.logs, f"img{inst['image']}_eps{inst['eps']}.log")
        cmd = [sys.executable, "abcrown.py",
               "--config", os.path.abspath(args.config),
               "--onnx_path", os.path.abspath(args.onnx),
               "--vnnlib_path", inst["vnnlib"],
               "--timeout", str(args.timeout),
               "--results_file", os.path.abspath(log_path + ".res")]
        start = time.time()
        try:
            proc = subprocess.run(cmd, cwd=args.abcrown, capture_output=True, text=True,
                                  timeout=args.timeout + 180)
            text = proc.stdout + proc.stderr
        except subprocess.TimeoutExpired as e:
            text = (e.stdout or "") if isinstance(e.stdout, str) else ""
            text += "\nResult: timeout\n"
        wall = time.time() - start
        with open(log_path, "w") as lf:
            lf.write(text)

        m = re.findall(r"^Result: (\S+)", text, re.M)
        raw = m[-1] if m else "error"
        result = RESULT_MAP.get(raw.lower(), raw)
        t = re.findall(r"^Time: ([0-9.]+)", text, re.M)
        analysis = float(t[-1]) if t else wall

        w.writerow(["abcrown", "abcrown", net, inst["image"], inst["label"], inst["eps"],
                    result, f"{analysis:.3f}", f"{wall:.3f}"])
        out.flush()
        print(f"[{k}/{len(instances)}] img {inst['image']} eps {inst['eps']}: {result} ({analysis:.2f}s)")

    out.close()
    print(f"done, results in {args.out}")


if __name__ == "__main__":
    main()
