import torch
import numpy as np
from PIL import Image
import io
import cv2
import base64
from pathlib import Path
from threading import Lock
from config import CONFIG, IDX_TO_CLASS
from model import SkinCancerHybrid_Pro
from utils import get_inference_transforms, process_metadata

torch.set_num_threads(1)
# Silence the PyTorch NNPACK warning for Cloud Run virtual CPUs
torch.backends.nnpack.enabled = False

print(f"Loading model on {CONFIG['device']}...")
model = SkinCancerHybrid_Pro(
    num_classes=CONFIG['num_classes'],
    num_meta_features=CONFIG['num_meta_features'],
)

def load_weights():
    path = Path(__file__).parent / "weights" / "best_model.pth"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    # Fresh clones contain only the split checkpoint. Support read-only hosts.
    with io.BytesIO() as checkpoint:
        for index in range(5):
            checkpoint.write(Path(f"{path}.part{index}").read_bytes())
        checkpoint.seek(0)
        return torch.load(checkpoint, map_location="cpu", weights_only=True)


model.load_state_dict(load_weights())
print("Model weights loaded.")

# 2. CLOUD TWEAK: Bulletproof evaluation mode (Must be outside the try block!)
model.to(CONFIG['device'])
model.eval()


class CustomGradCAM:
    """Lightweight Grad-CAM tailored for the hybrid image + metadata model."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

    def __enter__(self):
        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)
        return self

    def __exit__(self, *args):
        self.forward_hook.remove()
        self.backward_hook.remove()
        self.activations = self.gradients = None
        self.model.zero_grad(set_to_none=True)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, image_tensor, meta_tensor, target_class):
        self.model.zero_grad()

        logits = self.model(image_tensor, meta_tensor)
        score  = logits[0, target_class]
        score.backward()

        activations = self.activations.detach().cpu().numpy()[0]
        gradients   = self.gradients.detach().cpu().numpy()[0]
        weights     = np.mean(gradients, axis=(1, 2))

        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)  # ReLU

        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam


def predict_tta(model, image_tensor, meta_tensor):
    """4-view test-time augmentation: original, h-flip, v-flip, 90° rotation."""
    
    model.eval() # Double enforcing eval mode
    
    img_orig  = image_tensor.unsqueeze(0).to(CONFIG['device'])
    meta_batch = meta_tensor.unsqueeze(0).to(CONFIG['device'])

    views = [
        img_orig,
        torch.flip(img_orig, [3]),
        torch.flip(img_orig, [2]),
        torch.rot90(img_orig, 1, [2, 3]),
    ]

    probs_sum = torch.zeros(1, CONFIG['num_classes']).to(CONFIG['device'])
    with torch.no_grad():
        for view in views:
            probs_sum += torch.nn.functional.softmax(
                model(view, meta_batch), dim=1
            )

    return probs_sum / len(views)


_model_lock = Lock()


def run_inference(image_bytes, age, sex, localization):
    # Grad-CAM uses shared model hooks and gradients.
    with _model_lock:
        return _run_inference(image_bytes, age, sex, localization)


def _run_inference(image_bytes, age, sex, localization):
    """
    Run full inference pipeline.
    """
    image        = Image.open(image_bytes).convert("RGB")
    image_tensor = get_inference_transforms()(image)
    meta_tensor  = process_metadata(age, sex, localization)

    # 1. TTA prediction
    probs          = predict_tta(model, image_tensor, meta_tensor)
    probs          = probs.squeeze().cpu().numpy()
    sorted_indices = np.argsort(probs)[::-1]
    top_1_idx      = sorted_indices[0]

    # 2. Grad-CAM
    target_layer = model.stream_b.backbone[-1]

    img_batch  = image_tensor.unsqueeze(0).to(CONFIG['device'])
    img_batch.requires_grad_(True)
    meta_batch = meta_tensor.unsqueeze(0).to(CONFIG['device'])

    with CustomGradCAM(model, target_layer) as grad_cam:
        cam_heatmap = grad_cam.generate(img_batch, meta_batch, top_1_idx)

    # 3. Overlay heatmap
    img_arr     = np.array(image.resize((CONFIG['img_size'], CONFIG['img_size'])))
    cam_resized = cv2.resize(cam_heatmap, (img_arr.shape[1], img_arr.shape[0]))

    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * cam_resized), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = (heatmap_colored * 0.4 + img_arr * 0.6).astype(np.uint8)

    # 4. Encode overlay
    pil_overlay = Image.fromarray(superimposed)
    buf         = io.BytesIO()
    pil_overlay.save(buf, format="JPEG")
    cam_base64  = (
        "data:image/jpeg;base64,"
        + base64.b64encode(buf.getvalue()).decode("utf-8")
    )

    margin = float(probs[top_1_idx] - probs[sorted_indices[1]])

    return {
        "top_prediction": IDX_TO_CLASS[top_1_idx],
        "top_confidence": float(probs[top_1_idx]),
        "margin":         margin,
        "is_uncertain":   bool(margin < 0.15),
        "classes":        list(IDX_TO_CLASS.values()),
        "probabilities":  [float(probs[i]) for i in range(len(IDX_TO_CLASS))],
        "gradcam_base64": cam_base64,
        "has_activation": bool(cam_heatmap.max() > 0),
    }
