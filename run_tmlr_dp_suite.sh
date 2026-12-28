#!/usr/bin/env bash
# TMLR DP negative-result suite for 5-client non-IID CIFAR-10 FedBYOL.
# Usage: bash run_tmlr_dp_suite.sh [all|cpu|check1|check2|check3|check4]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="${TMLR_DP_OUT:-tmlr_dp_out}"
SECTION="${1:-all}"
if command -v python >/dev/null 2>&1; then
    PY=python
else
    PY=python3
fi
mkdir -p "$OUT"

run_train() {
    local name="$1"
    shift
    echo "=== ${name} ==="
    echo "$*"
    env "$@" \
        RUN_TAG="_${name}" \
        KNN_LOG="${OUT}/${name}.knn" \
        PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}" \
        "$PY" FedEMA_run.py 2>&1 | tee "${OUT}/${name}.log"
}

run_cpu() {
    echo "=== cpu ==="
    PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}" "$PY" utils/tmlr_dp_checks.py \
        2>&1 | tee "${OUT}/cpu.log"
}

run_check1() {
    local common=(
        DP_MODE=example DP_CALIBRATE=1 NORM=gn
        LOKI_ATTACK=0 SECGAUSS=0 LOKI_MODE=secagg
        NUM_ROUNDS=100 SIM_ROUNDS=20
    )
    run_train check1_lr0p1 "${common[@]}" LR_SCALE=0.1
    run_train check1_lr0p3 "${common[@]}" LR_SCALE=0.3
    run_train check1_lr1 "${common[@]}" LR_SCALE=1.0
    run_train check1_lr3 "${common[@]}" LR_SCALE=3.0
    run_train check1_gn1 "${common[@]}" LR_SCALE=1.0 NORM_GROUPS=1
}

run_check2() {
    run_train check2_gn100 \
        DP_MODE=example DP_CALIBRATE=1 NORM=gn \
        LOKI_ATTACK=0 SECGAUSS=0 LOKI_MODE=secagg \
        NUM_ROUNDS=100 SIM_ROUNDS=100 LR_SCALE=1.0
}

run_check3() {
    PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
        "from utils.tmlr_dp_checks import ClientCountScaling; ClientCountScaling().report()" \
        2>&1 | tee "${OUT}/check3_scaling.log"
    local common=(
        DP_MODE=client DP_CLIP=1e6 DP_DELTA=1e-5
        LOKI_ATTACK=1 SECGAUSS=0 LOKI_MODE=secagg
        NUM_ROUNDS=100 SIM_ROUNDS=20 NORM=bn
    )
    run_train check3_eps8 "${common[@]}" DP_EPS=8
    run_train check3_eps100 "${common[@]}" DP_EPS=100
    run_train check3_eps1e6 "${common[@]}" DP_EPS=1e6
    run_train check3_eps1e18 "${common[@]}" DP_EPS=1e18
}

run_check4() {
    local common=(
        DP_MODE=example DP_EPS=8 DP_CLIP=0.05 NORM=gn
        SECGAUSS=0 LOKI_MODE=secagg
        NUM_ROUNDS=100 SIM_ROUNDS=20
    )
    run_train check4_loki0 "${common[@]}" LOKI_ATTACK=0
    run_train check4_loki1 "${common[@]}" LOKI_ATTACK=1
}

case "$SECTION" in
    cpu) run_cpu ;;
    check1) run_check1 ;;
    check2) run_check2 ;;
    check3) run_check3 ;;
    check4) run_check4 ;;
    all)
        run_cpu
        run_check1
        run_check2
        run_check3
        run_check4
        ;;
    *)
        echo "usage: bash run_tmlr_dp_suite.sh [all|cpu|check1|check2|check3|check4]" >&2
        exit 2
        ;;
esac
