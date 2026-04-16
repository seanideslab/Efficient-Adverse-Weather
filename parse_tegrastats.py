import argparse
from pathlib import Path
import yaml
import torch
import torch.nn as nn

class DummyMWDSNet(nn.Module):
    """Placeholder network for export workflow demonstration.
    Replace this class with your real MW-DSNet implementation.
    """
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),
        )

    def forward(self, x):
        return self.body(x)

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_model(checkpoint: str | None):
    model = DummyMWDSNet().eval()
    if checkpoint:
        ckpt_path = Path(checkpoint)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            try:
                model.load_state_dict(state, strict=False)
            except Exception as exc:
                print(f"[WARN] Could not fully load checkpoint: {exc}")
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_shape = cfg["model"]["input_shape"]
    input_name = cfg["model"]["input_name"]
    opset = int(cfg["software"]["onnx_opset"])

    model = load_model(args.checkpoint)
    dummy = torch.randn(*input_shape, dtype=torch.float32)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=[input_name],
        output_names=["output"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,  # fixed-shape export per paper
    )
    print(f"[OK] Exported ONNX to {output_path}")

if __name__ == "__main__":
    main()
