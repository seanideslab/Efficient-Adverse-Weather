#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/repro_config.yaml}"
ONNX_PATH="${2:-artifacts/model.onnx}"
ENGINE_PATH="${3:-artifacts/model_fp16.engine}"

readarray -t CFG < <(python - "$CONFIG_PATH" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], "r", encoding="utf-8"))
shape = cfg["model"]["input_shape"]
workspace = int(cfg["builder"]["workspace_mib"])
precision = cfg["model"]["precision"].lower()
input_name = cfg["model"]["input_name"]
shape_str = f"{input_name}:{shape[0]}x{shape[1]}x{shape[2]}x{shape[3]}"
print(shape_str)
print(workspace)
print(precision)
PY
)

SHAPE_STR="${CFG[0]}"
WORKSPACE="${CFG[1]}"
PRECISION="${CFG[2]}"

mkdir -p "$(dirname "$ENGINE_PATH")"

CMD=(trtexec
  --onnx="$ONNX_PATH"
  --saveEngine="$ENGINE_PATH"
  --shapes="$SHAPE_STR"
  --workspace="$WORKSPACE"
  --verbose
)

if [[ "$PRECISION" == "fp16" ]]; then
  CMD+=(--fp16)
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"
echo "[OK] Built TensorRT engine: $ENGINE_PATH"
