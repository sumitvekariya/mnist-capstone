import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image

from train_model import SimpleMNISTModel


_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_transform = transforms.Compose(
    [
        # Input should already be 28x28; this keeps preprocessing consistent.
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ]
)


def _preprocess_to_mnist_tensor(img: Image.Image) -> Image.Image:
    """
    Convert an arbitrary drawn digit image into a centered 28x28 MNIST-like grayscale image.
    """
    img_gray = img.convert("L")
    arr = np.array(img_gray).astype(np.uint8)

    # If someone drew black on white, invert to match MNIST (digit bright on dark).
    if arr.mean() > 127:
        arr = 255 - arr

    # Threshold to find the digit strokes.
    mask = arr > 25
    if mask.sum() < 50:
        # Likely empty canvas: just fall back to a plain resize.
        return img_gray.resize((28, 28), resample=Image.Resampling.BILINEAR)

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    y0, y1 = int(rows.min()), int(rows.max())
    x0, x1 = int(cols.min()), int(cols.max())

    # Add a tiny margin so thin strokes don't get clipped.
    pad = 2
    y0 = max(0, y0 - pad)
    y1 = min(arr.shape[0] - 1, y1 + pad)
    x0 = max(0, x0 - pad)
    x1 = min(arr.shape[1] - 1, x1 + pad)

    digit = arr[y0 : y1 + 1, x0 : x1 + 1]

    h, w = digit.shape[:2]
    if h == 0 or w == 0:
        return img_gray.resize((28, 28), resample=Image.Resampling.BILINEAR)

    # Fit digit into a 20x20 box and center it in 28x28 (MNIST convention).
    target = 20
    scale = min(target / w, target / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    digit_img = Image.fromarray(digit, mode="L").resize(
        (new_w, new_h), resample=Image.Resampling.BILINEAR
    )

    canvas = Image.new("L", (28, 28), color=0)  # black background
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    canvas.paste(digit_img, (left, top))
    return canvas


def preprocess_image(img: Image.Image) -> Image.Image:
    """
    Public wrapper so UIs can visualize what the model actually sees.
    """
    return _preprocess_to_mnist_tensor(img)


def load_model(weights_path: str = "mnist_model.pth") -> nn.Module:
    """
    Loads a trained model from a file.
    Args:
        weights_path: The path to the model weights file.
    Returns:
        A trained model.
    """
    model = SimpleMNISTModel()
    state_dict = torch.load(weights_path, map_location=_device)
    model.load_state_dict(state_dict)
    model.to(_device)
    model.eval()
    return model


@torch.no_grad()
def predict_image(model: nn.Module, img: Image.Image):
    """
    img: a PIL Image (any size / mode). We will convert and normalize.
    Returns:
        predicted_digit (int),
        confidence (float between 0 and 1),
        probs (list of 10 floats for digits 0–9)
    """
    img_28 = _preprocess_to_mnist_tensor(img)
    tensor = _transform(img_28).unsqueeze(0).to(_device)  # shape (1, 1, 28, 28)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).cpu().squeeze(0)
    confidence, pred_idx = torch.max(probs, dim=0)
    return int(pred_idx.item()), float(confidence.item()), probs.tolist()