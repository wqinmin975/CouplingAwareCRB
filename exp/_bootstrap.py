"""_bootstrap.py — 统一把项目根加入 sys.path，并提供通用参数与输出工具"""

import json
import os
import sys

_PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

OUT = os.path.join(_PROJ, "out")
DATA = os.path.join(OUT, "data")
FIG = os.path.join(OUT, "fig")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def dump_json(name, obj):
    p = os.path.join(DATA, name + ".json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    return p


def dump_csv(name, header, rows):
    p = os.path.join(DATA, name + ".csv")
    with open(p, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    return p
