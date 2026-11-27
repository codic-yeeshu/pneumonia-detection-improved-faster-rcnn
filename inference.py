import os
import pickle
import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

try:
    from IPython import get_ipython
    from IPython.display import display

    _ipy = get_ipython()
    if _ipy is not None:
        _ipy.run_line_magic("matplotlib", "inline")
except ImportError:
    display = None

import phase3_training as pt

# -----------------------------------------------------------------------------
# 1. Load the Best Model Weights from Phase 3 Checkpoint
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector = pt.build_model(device, architecture="improved")

ckpt_path = os.path.join(pt.CHECKPOINT_DIR, "best.pth")
if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(pt.CHECKPOINT_DIR, "latest.pth")


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy"):
            return lambda *args, **kwargs: None
        return super().find_class(module, name)


class SafePickle:
    Unpickler = SafeUnpickler
    load = pickle.load
    loads = pickle.loads


try:
    ckpt = torch.load(ckpt_path, map_location=device, pickle_module=SafePickle)
except Exception:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

detector.load_state_dict(ckpt["model_state_dict"])
detector.eval()
print(f"Loaded: {ckpt_path} (Best mAP: {ckpt.get('best_val_map', 0):.4f})")

# -----------------------------------------------------------------------------
# 2. Load Test Dataset (Filtering for Patients with Confirmed Pneumonia)
# -----------------------------------------------------------------------------
labels_df = pd.read_csv(pt.LABEL_PATH)
test_split_path = os.path.join(pt.DATA_DIR, "splits", "test_ids.csv")
test_ids = pd.read_csv(test_split_path)["patientId"].values[: pt.TEST_SUBSET]
test_dataset = pt.PneumoniaDatasetV2(
    test_ids, labels_df, pt.IMAGE_DIR, pt.IMAGE_SIZE, train=False
)

# Find positive test patients (those with actual ground-truth pneumonia boxes)
positive_indices = [
    i for i in range(len(test_dataset)) if len(test_dataset[i][1]["boxes"]) > 0
]
print(f"Found {len(positive_indices)} confirmed pneumonia patients in test subset.")

# Initialize Grad-CAM hooked to FPN P4
gradcam = pt.FasterRCNNGradCAM(detector, target_layer=detector.backbone.fpn.smooth_p4)

# -----------------------------------------------------------------------------
# 3. Render Top 5 Patients Directly Below the Cell (or Save to Disk)
# -----------------------------------------------------------------------------
NUM_PATIENTS_TO_SHOW = 5
SCORE_THRESHOLD = 0.05  # Shows confident detections

for rank, idx in enumerate(positive_indices[:NUM_PATIENTS_TO_SHOW]):
    img_tensor, target = test_dataset[idx]
    pid = test_dataset.patient_ids[idx]
    gt_boxes = target["boxes"].numpy()
    raw_img = img_tensor[0].cpu().numpy()

    # Model inference
    with torch.no_grad():
        preds = detector([img_tensor.to(device)])[0]
        boxes = preds["boxes"].cpu().numpy()
        scores = preds["scores"].cpu().numpy()
        labels = preds["labels"].cpu().numpy()

    # Filter for pneumonia foreground class (label == 1)
    fg = labels == 1
    boxes = boxes[fg]
    scores = scores[fg]
    nms_boxes, nms_scores = pt.soft_nms(
        boxes, scores, sigma=0.5, Nt=0.3, threshold=SCORE_THRESHOLD
    )

    # Generate Grad-CAM heatmap
    cam_map, top_sc, _ = gradcam.generate_cam(img_tensor, device=device)
    cam_uint8 = np.uint8(255 * cam_map)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB) / 255.0
    img_3ch = np.stack([raw_img, raw_img, raw_img], axis=-1)
    cam_overlay = np.clip(0.60 * img_3ch + 0.40 * heatmap_rgb, 0.0, 1.0)

    # Create figure with 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # --- PANEL 1: DETECTION COMPARISON ---
    ax_det = axes[0]
    ax_det.imshow(raw_img, cmap="gray")

    # 1. Draw Actual Ground Truth Boxes (GREEN)
    for b in gt_boxes:
        x1, y1, x2, y2 = b
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, lw=2.5, ec="#00FF00", fc="none"
        )
        ax_det.add_patch(rect)
        ax_det.text(
            x1,
            max(y1 - 6, 12),
            "GT Pneumonia",
            color="#00FF00",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7),
        )

    # 2. Draw Model Predicted Boxes (RED)
    for b, sc in zip(nms_boxes[:3], nms_scores[:3]):  # Top 3 predictions
        x1, y1, x2, y2 = b
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--"
        )
        ax_det.add_patch(rect)
        ax_det.text(
            x1,
            min(y2 + 14, pt.IMAGE_SIZE - 5),
            f"Pred: {sc:.2f}",
            color="#FF2222",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7),
        )

    ax_det.set_title(
        f"Patient {pid}\n[GREEN = Ground Truth | RED = Model Prediction]",
        fontsize=11,
        fontweight="bold",
    )
    ax_det.axis("off")

    # --- PANEL 2: GRAD-CAM EXPLAINABILITY ---
    ax_cam = axes[1]
    ax_cam.imshow(cam_overlay)
    for b in gt_boxes:
        x1, y1, x2, y2 = b
        ax_cam.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#00FF00", fc="none"
            )
        )
    for b, sc in zip(nms_boxes[:2], nms_scores[:2]):
        x1, y1, x2, y2 = b
        ax_cam.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--"
            )
        )
    ax_cam.set_title(
        f"Grad-CAM Heatmap (FPN P4)\nAttributed Detection Score: {top_sc:.2f}",
        fontsize=11,
        fontweight="bold",
    )
    ax_cam.axis("off")

    plt.tight_layout()
    if display is not None:
        display(fig)
    else:
        os.makedirs("results", exist_ok=True)
        out_path = os.path.join("results", f"inference_{rank + 1:02d}_{pid}.png")
        plt.savefig(out_path, dpi=150)
        print(f"Saved: {out_path}")
    plt.close(fig)

gradcam.remove_hooks()
print("Done! All 5 patient comparisons rendered.")
