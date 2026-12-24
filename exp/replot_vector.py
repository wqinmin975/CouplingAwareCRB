"""replot_vector.py — 只用已存档数据重画 Fig. 2/3/5 的矢量 PDF（不重算实验）。

原因：a7 的两路径最小二乘对 BLAS 线程数敏感（60 次的局部极小会漂），b10 的
计时随机器负载变化；若直接重跑脚本，图会与论文表 III/VII 的数字不一致。
这里把 out/data 里的存档数据喂回原来的绘图函数，保证图与表同源。
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

DATA = os.path.join(ROOT, "out", "data")


def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def load_csv(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))


def num(key, val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return val


def main():
    # ---- Fig. 2 -------------------------------------------------------
    import a7_crb_mc as a7

    d = load_json("a7_mc_crb.json")
    a7.make_figure(d["single"], d["strong"], d["coupled"], d["separated"], d["snrs"])
    print("[replot] Fig.2  a7_crb_tightness.png/.pdf")

    # ---- Fig. 3 -------------------------------------------------------
    import b6_support_repair as b6

    d = load_json("b6_support_repair.json")
    b6.make_figure(d["steps"], d["f1_vs_snr_lam3"], d["f1_vs_snr_lam20"],
                   d["penalty_sweep"], d["table8"])
    print("[replot] Fig.3  b6_support_repair.png/.pdf")

    # ---- Fig. 5 -------------------------------------------------------
    import b10_baselines as b10

    rows = [{k: (num(k, v) if k != "K" else int(v)) for k, v in r.items()}
            for r in load_csv("b10_baselines.csv")]
    scal = [{k: num(k, v) if k in ("t_admm_per_iter", "t_fista_per_iter") else int(v)
             for k, v in r.items()} for r in load_csv("b10_scaling.csv")]
    b10.plot(rows, scal)
    print("[replot] Fig.5  b10_baselines.png/.pdf")


if __name__ == "__main__":
    main()
