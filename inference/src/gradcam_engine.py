import base64
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, Field
import torch
import torch.nn.functional as F
from inference.src.model_def import MODALITY_CLASSES, DiagnosticScanNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("diagnostic-inference")

BASE_INFERENCE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_INFERENCE_DIR / "artifacts"
ONNX_PATH = ARTIFACT_DIR / "diagnostic_resnet_lite.onnx"
PT_PATH = ARTIFACT_DIR / "diagnostic_resnet_lite.pt"
INPUT_SIZE = 224


class InferenceRequest(BaseModel):
    request_id: str
    modality: str = Field(default="chest_xray")
    tensor_shape: list[int]
    tensor_b64: str


class ProbabilityItem(BaseModel):
    label: str
    probability: float


class InferenceResponse(BaseModel):
    request_id: str
    modality: str
    predicted_label: str
    confidence: float
    probabilities: list[ProbabilityItem]
    gradcam_map: list[list[float]]
    inference_ms: float
    runtime: str


class InferenceEngine:
    def __init__(self) -> None:
        self.ort_session = None
        self.torch_cam_model: DiagnosticScanNet | None = None
        self.input_name: str = "input"
        self.runtime_name: str = "PyTorch CPU (Inference Mode)"

    def _ensure_artifacts(self) -> None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(42)
        model = DiagnosticScanNet(num_classes=3)
        model.eval()

        if not PT_PATH.exists():
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "num_classes": 3,
                    "input_size": INPUT_SIZE,
                },
                PT_PATH,
            )

        if not ONNX_PATH.exists():
            try:
                dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
                torch.onnx.export(
                    model,
                    dummy_input,
                    str(ONNX_PATH),
                    export_params=True,
                    opset_version=17,
                    do_constant_folding=True,
                    input_names=["input"],
                    output_names=["logits"],
                )
            except Exception as exc:
                logger.warning("Skipping ONNX export due to environment restriction: %s", exc)

    def initialize(self) -> None:
        self._ensure_artifacts()

        checkpoint = torch.load(PT_PATH, map_location="cpu", weights_only=True)
        cam_model = DiagnosticScanNet(num_classes=checkpoint.get("num_classes", 3))
        cam_model.load_state_dict(checkpoint["state_dict"])
        cam_model.eval()
        self.torch_cam_model = cam_model

        if ONNX_PATH.exists():
            try:
                import onnxruntime as ort

                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 4
                sess_options.inter_op_num_threads = 1
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                self.ort_session = ort.InferenceSession(
                    str(ONNX_PATH),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                self.input_name = self.ort_session.get_inputs()[0].name
                warmup_tensor = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
                self.ort_session.run(None, {self.input_name: warmup_tensor})
                self.runtime_name = "ONNX Runtime 1.x (CPUExecutionProvider)"
                logger.info("ONNX Runtime session initialized and warmed up.")
                return
            except Exception as exc:
                logger.warning("ONNX Runtime unavailable, falling back to PyTorch CPU: %s", exc)

        warmup_torch = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
        with torch.inference_mode():
            _ = self.torch_cam_model(warmup_torch)
        self.runtime_name = "PyTorch CPU (Inference Mode)"
        logger.info("PyTorch Grad-CAM & inference model warmed up successfully.")

    def compute_gradcam(self, tensor_nchw: np.ndarray, class_idx: int) -> np.ndarray:
        assert self.torch_cam_model is not None

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def forward_hook(_module, _inputs, output):
            activations.append(output)

        def full_backward_hook(_module, _grad_input, grad_output):
            gradients.append(grad_output[0])

        target_layer = self.torch_cam_model.target_stage[-1].pw_bn
        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(full_backward_hook)

        try:
            x_torch = torch.from_numpy(tensor_nchw).to(dtype=torch.float32)
            self.torch_cam_model.zero_grad(set_to_none=True)
            logits = self.torch_cam_model(x_torch)
            target_score = logits[0, class_idx]
            target_score.backward()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()

        if not activations or not gradients:
            return np.zeros((14, 14), dtype=np.float32)

        act_map = activations[0].detach()[0]
        grad_map = gradients[0].detach()[0]

        weights = torch.mean(grad_map, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * act_map, dim=0)
        cam = F.relu(cam)

        cam_np = cam.numpy().astype(np.float32)
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return cam_np

    def predict(self, tensor_nchw: np.ndarray, modality: str) -> tuple[str, float, list[ProbabilityItem], np.ndarray, float]:
        assert self.torch_cam_model is not None

        t0 = time.perf_counter()
        if self.ort_session is not None:
            ort_outputs = self.ort_session.run(None, {self.input_name: tensor_nchw})
            logits = ort_outputs[0][0]
        else:
            x_torch = torch.from_numpy(tensor_nchw).to(dtype=torch.float32)
            with torch.inference_mode():
                logits = self.torch_cam_model(x_torch)[0].numpy()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        class_labels = MODALITY_CLASSES.get(modality, MODALITY_CLASSES["chest_xray"])
        class_labels = class_labels[: len(probs)]

        top_idx = int(np.argmax(probs))
        predicted_label = class_labels[top_idx]
        confidence = float(probs[top_idx])

        prob_items = sorted(
            [
                ProbabilityItem(label=label, probability=round(float(prob), 4))
                for label, prob in zip(class_labels, probs)
            ],
            key=lambda item: item.probability,
            reverse=True,
        )

        cam_2d = self.compute_gradcam(tensor_nchw, top_idx)
        return predicted_label, confidence, prob_items, cam_2d, round(inference_ms, 2)


engine = InferenceEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.initialize()
    yield


app = FastAPI(
    title="Diagnostic ONNX Inference & Grad-CAM Service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "onnx_loaded": engine.ort_session is not None,
        "runtime": engine.runtime_name,
        "input_size": INPUT_SIZE,
    }


@app.post("/infer", response_model=InferenceResponse)
async def infer(req: InferenceRequest) -> InferenceResponse:
    if engine.torch_cam_model is None:
        raise HTTPException(status_code=503, detail="Inference model is not initialized.")

    try:
        raw_tensor = base64.b64decode(req.tensor_b64)
        tensor_nchw = np.frombuffer(raw_tensor, dtype=np.float32).reshape(req.tensor_shape)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tensor payload: {exc}") from exc

    expected_shape = (1, 3, INPUT_SIZE, INPUT_SIZE)
    if tuple(tensor_nchw.shape) != expected_shape:
        raise HTTPException(
            status_code=400,
            detail=f"Expected tensor shape {expected_shape}, got {tuple(tensor_nchw.shape)}.",
        )

    predicted_label, confidence, prob_items, cam_2d, inference_ms = engine.predict(tensor_nchw, req.modality)

    return InferenceResponse(
        request_id=req.request_id,
        modality=req.modality,
        predicted_label=predicted_label,
        confidence=round(confidence, 4),
        probabilities=prob_items,
        gradcam_map=cam_2d.tolist(),
        inference_ms=inference_ms,
        runtime=engine.runtime_name,
    )