import argparse
from pathlib import Path
import torch
from inference.src.model_def import DiagnosticScanNet


def export_models(artifact_dir: Path, input_size: int = 224) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    model = DiagnosticScanNet(num_classes=3)
    model.eval()

    pt_path = artifact_dir / "diagnostic_resnet_lite.pt"
    onnx_path = artifact_dir / "diagnostic_resnet_lite.onnx"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_classes": 3,
            "input_size": input_size,
        },
        pt_path,
    )

    dummy_input = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    print(f"Exported PyTorch weights to: {pt_path}")
    print(f"Exported ONNX model to: {onnx_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DiagnosticScanNet weights and ONNX graph.")
    parser.add_argument("--artifact-dir", type=Path, default=Path("/app/artifacts"))
    parser.add_argument("--input-size", type=int, default=224)
    args = parser.parse_args()
    export_models(args.artifact_dir, args.input_size)


if __name__ == "__main__":
    main()