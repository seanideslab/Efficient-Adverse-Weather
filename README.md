import argparse
from pathlib import Path
import yaml

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    shape = cfg["model"]["input_shape"]
    precision = "int8" if args.int8 else cfg["model"]["precision"]
    workspace = cfg["builder"]["workspace_mib"]

    # This file is intentionally conservative and dependency-light.
    # In an actual Jetson/TensorRT environment, replace this stub with the
    # full TensorRT builder API logic.
    engine_path = Path(args.engine)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_text(
        f"Placeholder TensorRT engine build manifest\n"
        f"onnx={args.onnx}\n"
        f"precision={precision}\n"
        f"shape={shape}\n"
        f"workspace_mib={workspace}\n",
        encoding="utf-8",
    )
    print("[INFO] TensorRT Python build stub executed.")
    print("[INFO] Replace this stub with real TensorRT builder code on Jetson.")
    print(f"[OK] Wrote manifest to {engine_path}")

if __name__ == "__main__":
    main()
