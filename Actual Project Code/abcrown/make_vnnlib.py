"""Generate VNNLIB robustness specs from ERAN's mnist_test.csv.

Each row of the csv is: label, 784 pixel values (0-255).
For every image and epsilon we write one .vnnlib file with the L-inf box
[x - eps, x + eps] clipped to [0, 1], the same box ERAN uses.
The ERAN onnx networks already normalize inside the model, so pixels stay in [0, 1].

Usage:
  python make_vnnlib.py --csv mnist_test.csv --out vnnlib --n 100 --eps 0.01 0.03 0.05
"""
import argparse
import csv
import os


def write_spec(path, pixels, label, eps, header):
    with open(path, "w") as f:
        f.write(f"; {header}\n")
        for i in range(len(pixels)):
            f.write(f"(declare-const X_{i} Real)\n")
        for j in range(10):
            f.write(f"(declare-const Y_{j} Real)\n")
        f.write("\n; input box\n")
        for i, p in enumerate(pixels):
            lb = max(0.0, p - eps)
            ub = min(1.0, p + eps)
            f.write(f"(assert (<= X_{i} {ub:.8f}))\n")
            f.write(f"(assert (>= X_{i} {lb:.8f}))\n")
        f.write("\n; unsafe if any other class scores at least as high as the true label\n")
        f.write("(assert (or\n")
        for j in range(10):
            if j != label:
                f.write(f"    (and (>= Y_{j} Y_{label}))\n")
        f.write("))\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="vnnlib")
    ap.add_argument("--n", type=int, default=100, help="number of images to use")
    ap.add_argument("--eps", type=float, nargs="+", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    with open(args.csv) as f:
        for row in csv.reader(f):
            if row:
                rows.append(row)

    instances = []
    for idx, row in enumerate(rows[: args.n]):
        label = int(float(row[0]))
        pixels = [float(v) / 255.0 for v in row[1:]]
        for eps in args.eps:
            name = f"img{idx}_eps{eps}.vnnlib"
            path = os.path.abspath(os.path.join(args.out, name))
            write_spec(path, pixels, label, eps, f"image {idx}, label {label}, eps {eps}")
            instances.append((idx, label, eps, path))

    list_path = os.path.join(args.out, "instances.csv")
    with open(list_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "eps", "vnnlib"])
        w.writerows(instances)
    print(f"wrote {len(instances)} specs to {args.out}/ (list in {list_path})")


if __name__ == "__main__":
    main()
