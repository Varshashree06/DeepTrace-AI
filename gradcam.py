"""Grad-CAM on the last convolutional block of EfficientNet-B0."""
import threading

import cv2
import numpy as np
import torch
from PIL import Image

_LOCK = threading.Lock()  # the cached model is shared between browser sessions


def grad_cam(model, tensor, label):
    """Return a 0..1 map showing regions that support the predicted class."""
    store = {}
    with _LOCK:
        hook = model.backbone.features[-1].register_forward_hook(lambda m, i, o: store.update(a=o))
        try:
            with torch.enable_grad():
                logit = model(tensor)[0]
                score = logit if label == "FAKE" else -logit  # one logit: negate it for REAL
                grads = torch.autograd.grad(score, store["a"])[0]
        finally:
            hook.remove()
    cam = torch.relu((grads.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().cpu().numpy()
    if not np.isfinite(cam).all() or cam.max() <= 0:
        raise RuntimeError("Grad-CAM found no positive evidence to display for this image.")
    return cam / cam.max()


def visualise(image, cam, alpha=0.45):
    """Return (heatmap, overlay) aligned with the image the model actually saw."""
    big = cv2.resize(cam, image.size, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * big), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    over = cv2.addWeighted(heat, alpha, np.asarray(image), 1 - alpha, 0)
    return Image.fromarray(heat), Image.fromarray(over)
