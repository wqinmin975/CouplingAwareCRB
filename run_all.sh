#!/usr/bin/env bash
# run_all.sh — 一键复现：核心自检 + 13 组实验，产物落在 out/
#
# 用法：
#   bash run_all.sh            # 全量（含 A7 MC / B7 / B8 / NOMP，约 10~12 分钟）
#   bash run_all.sh --quick    # 只跑核心自检与 A1/B4（约 30 秒）

set -euo pipefail
cd "$(dirname "$0")"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

QUICK=0
for a in "$@"; do
  case "$a" in
    --quick) QUICK=1 ;;
    *) echo "未知参数: $a"; exit 2 ;;
  esac
done

mkdir -p out/data out/fig logs

banner() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
fail()   { printf '\033[31m[FAIL] %s\033[0m\n' "$1"; exit 1; }

banner "0/13 环境检查"
python3 - <<'PY'
import numpy, sys
print(f"python  {sys.version.split()[0]}")
print(f"numpy   {numpy.__version__}")
try:
    import matplotlib
    print(f"matplotlib {matplotlib.__version__}")
except Exception:
    print("matplotlib 缺失（仅影响出图，不影响数据）")
PY

banner "1/13 单元测试（FIM / 算子 / ADMM / CRB / fill-swap 断言）"
python3 -m unittest discover -s tests -p "test_*.py" -v 2>&1 | tail -20 \
  || fail "单元测试未通过，后续实验不再执行"

if [ "$QUICK" = "1" ]; then
  banner "2/13 A1 FIM 自检（quick 模式）"
  python3 exp/a1_fim_selfcheck.py || fail "A1"
  banner "3/13 B4 算子等价性（quick 模式）"
  python3 exp/b4_operator_equivalence.py || fail "B4"
  banner "quick 模式结束"
  echo "产物：out/data, out/fig"
  exit 0
fi

banner "2/13 A1 解析 FIM 自检"
python3 exp/a1_fim_selfcheck.py || fail "A1"

banner "3/13 A2/A3/A4 联合 CRB 耦合扫描"
python3 exp/a2_kappa_scan.py || fail "A2"

banner "4/13 B1/B3 ADMM 收敛诊断与 rho 鲁棒性"
python3 exp/b1_admm_convergence.py || fail "B1"

banner "5/13 B2 凸最优性独立对拍（FISTA）"
python3 exp/b2_optimality_check.py || fail "B2"

banner "6/13 B4/B9 算子等价性 + block-RIP 估计"
python3 exp/b4_operator_equivalence.py || fail "B4"

banner "7/13 B6 fill-swap 支撑修复（残差台阶 / F1 / penalty / 表8 型）"
python3 exp/b6_support_repair.py || fail "B6"

banner "8/13 A7 CRB 紧致性蒙特卡洛（单路径 / 联合 vs 解耦）"
python3 exp/a7_crb_mc.py || fail "A7"

banner "9/10 B7 SCA 离网精修的定点收敛"
python3 exp/b7_sca_convergence.py || fail "B7"

banner "10/13 B8 误差分解（网格 / 支撑 / 角度离网）"
python3 exp/b8_error_decomposition.py || fail "B8"

banner "11/13 A9 u_t=u_r 等式约束的敏感性"
python3 exp/a9_ut_ur.py || fail "A9"

banner "12/13 B11 连续域基线 NOMP 对比"
python3 exp/b11_nomp.py || fail "B11"

banner "13/13 B12 中等规模端到端（M=N=64, K=65536）"
python3 exp/b12_medium.py || fail "B12"
python3 exp/b13_multipath.py || fail "B13"
python3 exp/b14_blind.py || fail "B14"
python3 exp/b15_replay.py || fail "B15"

banner "汇总"
python3 - <<'PY'
import json, os, glob
d = "out/data"
print(f"数据文件 {len(glob.glob(d+'/*'))} 个:")
for p in sorted(glob.glob(d + "/*")):
    print("  ", os.path.basename(p))
fig = sorted(glob.glob("out/fig/*.png"))
print(f"图 {len(fig)} 张:")
for p in fig:
    print("  ", os.path.basename(p))
PY

echo
echo "全部完成：out/data 为数据源（可直接导 PGFPlots），out/fig 为预览图。"
echo "下一步待实现（见 README 的 TODO）：P>2 多路径 pair-wise 实验、真实信道回放。"
