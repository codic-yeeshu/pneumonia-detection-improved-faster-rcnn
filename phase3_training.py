"""
Pneumonia Detection Using an Improved Algorithm Based on Faster R-CNN
=====================================================================
PHASE 3: Final Model Optimization and Training Implementation

Improvements integrated:
  1. Enhanced Data Augmentation (affine + photometric, box-aware)
  2. Improved Multi-scale FPN with correct spatial downsampling
     and learnable weighted feature fusion
  3. Grad-CAM Explainability (post-training)

Hardware target : NVIDIA Tesla T4 (~14.56 GB)
Runtime budget  : 6 hours strict
Image resolution: 512 x 512

Use in JupyterLab: each '# %%' line marks a new cell boundary.
"""

# %%
# =============================================================================
# CELL 1 — IMPORTS AND CONFIGURATION
# =============================================================================

import os, sys, json, csv, time, copy, random, math, zipfile, subprocess
from pathlib import Path
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
import pydicom
import matplotlib
matplotlib.use("Agg")           # non-interactive backend; safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

# ---- Paths ----------------------------------------------------------------
DATA_DIR       = os.path.join(os.path.expanduser("~"), "pneumonia_data")
ZIP_PATH       = os.path.join(DATA_DIR, "rsna-pneumonia-detection-challenge.zip")
EXTRACTED_DIR  = os.path.join(DATA_DIR, "rsna_data")
IMAGE_DIR      = os.path.join(EXTRACTED_DIR, "stage_2_train_images")
LABEL_PATH     = os.path.join(EXTRACTED_DIR, "stage_2_train_labels.csv")
CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints", "phase3")
RESULTS_DIR    = os.path.join(DATA_DIR, "results", "phase3")

# ---- Training hyper-parameters (Phase 3) -----------------------------------
IMAGE_SIZE         = 512
BATCH_SIZE         = 1        # physical batch size
GRAD_ACCUMULATION  = 2        # effective batch size = 2
MAX_EPOCHS         = 10
LEARNING_RATE      = 0.001
MOMENTUM           = 0.9
WEIGHT_DECAY       = 0.0001
GRAD_CLIP_NORM     = 5.0
NUM_WORKERS        = 2
RANDOM_SEED        = 42

# ---- Dataset split sizes ---------------------------------------------------
MAX_TRAIN_SUBSET   = 12000
VAL_SUBSET         = 300
TEST_SUBSET        = 500
TEST_SPLIT_RATIO   = 0.20

# ---- RPN proposal limits ---------------------------------------------------
RPN_PRE_NMS_TRAIN  = 2000
RPN_POST_NMS_TRAIN = 1000
RPN_PRE_NMS_TEST   = 1000
RPN_POST_NMS_TEST  = 500

# ---- Runtime budget (seconds) ----------------------------------------------
TOTAL_BUDGET       = 6 * 3600
INIT_BUDGET        = 20 * 60
TRAIN_BUDGET       = 4 * 3600 + 15 * 60   # 4 h 15 min
EVAL_BUDGET        = 45 * 60
SAFETY_BUFFER      = 40 * 60
RUNTIME_MARGIN     = 0.20
CKPT_EVERY_STEPS   = 200

# ---- Throughput benchmark config -------------------------------------------
BENCH_WARMUP_ITERS = 20
BENCH_MEASURE_ITERS = 50

# ---- Reproducibility -------------------------------------------------------
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[CONFIG] Device : {DEVICE}")
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"[CONFIG] GPU    : {torch.cuda.get_device_name()}")
    print(f"[CONFIG] VRAM   : {gpu.total_memory / (1024**3):.2f} GB")
print(f"[CONFIG] PyTorch: {torch.__version__}")

for d in [CHECKPOINT_DIR, RESULTS_DIR,
          os.path.join(RESULTS_DIR, "detections"),
          os.path.join(RESULTS_DIR, "gradcam"),
          os.path.join(DATA_DIR, "splits")]:
    os.makedirs(d, exist_ok=True)


# %%
# =============================================================================
# CELL 2 — DATASET DOWNLOAD  (reused from existing code)
# =============================================================================

def download_dataset():
    """Download and extract the RSNA Pneumonia dataset via Kaggle API."""
    if os.path.isdir(IMAGE_DIR) and len(os.listdir(IMAGE_DIR)) > 100:
        print(f"[OK] Dataset already at {EXTRACTED_DIR}")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(ZIP_PATH):
        print("[DL] Downloading dataset via Kaggle API ...")
        subprocess.run(
            ["kaggle", "competitions", "download",
             "-c", "rsna-pneumonia-detection-challenge", "-p", DATA_DIR],
            check=True,
        )
    if not os.path.isdir(IMAGE_DIR):
        print("[EX] Extracting dataset ...")
        os.makedirs(EXTRACTED_DIR, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACTED_DIR)


# %%
# =============================================================================
# CELL 3 — DATA SPLITS
# =============================================================================

def setup_data_splits(labels_df):
    """
    Load or create patient-level train / val / test splits.
    • Reuses the saved train/test split from earlier phases.
    • Creates a fixed 300-image validation set from the training partition.
    • Caps training at MAX_TRAIN_SUBSET and test at TEST_SUBSET.
    """
    split_dir = os.path.join(DATA_DIR, "splits")
    train_path = os.path.join(split_dir, "train_ids.csv")
    test_path  = os.path.join(split_dir, "test_ids.csv")
    val_path   = os.path.join(split_dir, "phase3_val_ids.csv")

    all_pids = labels_df["patientId"].unique()

    # --- Train / Test ---
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("[SPLIT] Loading saved train/test split")
        train_ids = pd.read_csv(train_path)["patientId"].values
        test_ids  = pd.read_csv(test_path)["patientId"].values
    else:
        print("[SPLIT] Creating new train/test split")
        train_ids, test_ids = train_test_split(
            all_pids, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_SEED
        )
        pd.DataFrame({"patientId": train_ids}).to_csv(train_path, index=False)
        pd.DataFrame({"patientId": test_ids}).to_csv(test_path, index=False)

    # --- Validation (from training partition) ---
    if os.path.exists(val_path):
        val_ids   = pd.read_csv(val_path)["patientId"].values
        val_set   = set(val_ids)
        train_ids = np.array([p for p in train_ids if p not in val_set])
    else:
        rng = np.random.RandomState(RANDOM_SEED)
        shuffled = train_ids.copy()
        rng.shuffle(shuffled)
        val_ids   = shuffled[:VAL_SUBSET]
        train_ids = shuffled[VAL_SUBSET:]
        pd.DataFrame({"patientId": val_ids}).to_csv(val_path, index=False)

    # --- Cap sizes ---
    if len(train_ids) > MAX_TRAIN_SUBSET:
        train_ids = train_ids[:MAX_TRAIN_SUBSET]
    if len(test_ids) > TEST_SUBSET:
        test_ids = test_ids[:TEST_SUBSET]

    print(f"[SPLIT] Train={len(train_ids)}  Val={len(val_ids)}  Test={len(test_ids)}")
    return list(train_ids), list(val_ids), list(test_ids)


# %%
# =============================================================================
# CELL 4 — IMPROVEMENT 1: ENHANCED DATA AUGMENTATION + DATASET
# =============================================================================

def apply_phase3_augmentation(image, boxes, img_h, img_w):
    """
    Phase 3 enhanced augmentation applied to **training images only**.
      • Random rotation          : [-5, +5] degrees
      • Random translation       : up to 2 % of image dims
      • Brightness variation     : [0.9, 1.1]
      • Contrast variation       : [0.9, 1.1]
      • NO vertical flip.
    Bounding boxes are transformed via the same affine matrix applied to
    all four corners, then re-axis-aligned and clipped.
    Negative images (empty boxes) are augmented (image-only) and preserved.
    """
    # ---- Affine: rotation + translation ------------------------------------
    angle = np.random.uniform(-5.0, 5.0)
    tx    = np.random.uniform(-0.02, 0.02) * img_w
    ty    = np.random.uniform(-0.02, 0.02) * img_h

    center = (img_w / 2.0, img_h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)      # 2 x 3
    M[0, 2] += tx
    M[1, 2] += ty

    image = cv2.warpAffine(image, M, (img_w, img_h),
                           borderMode=cv2.BORDER_REFLECT_101)

    # ---- Transform all four corners of every box ---------------------------
    if len(boxes) > 0:
        new_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            corners = np.array([[x1, y1, 1],
                                [x2, y1, 1],
                                [x2, y2, 1],
                                [x1, y2, 1]], dtype=np.float64)
            transformed = (M @ corners.T).T                # (4, 2)
            nx1 = np.clip(transformed[:, 0].min(), 0, img_w)
            ny1 = np.clip(transformed[:, 1].min(), 0, img_h)
            nx2 = np.clip(transformed[:, 0].max(), 0, img_w)
            ny2 = np.clip(transformed[:, 1].max(), 0, img_h)
            if (nx2 - nx1) > 4 and (ny2 - ny1) > 4:
                new_boxes.append([nx1, ny1, nx2, ny2])
        boxes = (np.array(new_boxes, dtype=np.float32)
                 if new_boxes else np.zeros((0, 4), dtype=np.float32))

    # ---- Brightness --------------------------------------------------------
    bfactor = np.random.uniform(0.9, 1.1)
    image = np.clip(image.astype(np.float32) * bfactor, 0, 255).astype(np.uint8)

    # ---- Contrast ----------------------------------------------------------
    cfactor = np.random.uniform(0.9, 1.1)
    mean_v  = image.mean()
    image   = np.clip((image.astype(np.float32) - mean_v) * cfactor + mean_v,
                      0, 255).astype(np.uint8)

    return image, boxes


class PneumoniaDatasetV2(Dataset):
    """Phase 3 dataset with enhanced augmentation (Improvement 1)."""

    def __init__(self, patient_ids, labels_df, image_dir, image_size, train=False):
        self.patient_ids = list(patient_ids)
        self.image_dir   = image_dir
        self.image_size  = image_size
        self.train       = train

        pos = labels_df[labels_df["Target"] == 1].copy()
        self.annotations = {pid: grp for pid, grp in pos.groupby("patientId")}

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]

        # ---- Load DICOM and normalise to uint8 ----------------------------
        ds    = pydicom.dcmread(os.path.join(self.image_dir, pid + ".dcm"))
        image = ds.pixel_array.astype(np.float32)
        image -= image.min()
        if image.max() > 0:
            image /= image.max()
        image = (image * 255).astype(np.uint8)
        orig_h, orig_w = image.shape

        # ---- CLAHE ---------------------------------------------------------
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # ---- Bounding boxes ------------------------------------------------
        if pid in self.annotations:
            rows  = self.annotations[pid]
            boxes = np.array(
                [[r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"]]
                 for _, r in rows.iterrows()],
                dtype=np.float32,
            )
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)

        # ---- Phase 3 augmentation (train only) -----------------------------
        if self.train:
            image, boxes = apply_phase3_augmentation(image, boxes, orig_h, orig_w)

        # ---- Resize --------------------------------------------------------
        sx = self.image_size / orig_w
        sy = self.image_size / orig_h
        image = cv2.resize(image, (self.image_size, self.image_size))
        if len(boxes) > 0:
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self.image_size)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self.image_size)

        # ---- To tensor -----------------------------------------------------
        image = np.stack([image, image, image], axis=0)
        image = torch.from_numpy(image.copy()).float() / 255.0
        boxes = torch.as_tensor(boxes, dtype=torch.float32)

        area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if len(boxes) > 0 else torch.zeros(0, dtype=torch.float32))

        target = {
            "boxes":    boxes,
            "labels":   torch.ones(len(boxes), dtype=torch.int64),
            "image_id": torch.tensor([idx]),
            "area":     area,
            "iscrowd":  torch.zeros(len(boxes), dtype=torch.int64),
        }
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


# %%
# =============================================================================
# CELL 5 — MODEL ARCHITECTURE & IMPROVEMENT 2: IMPROVED MULTI-SCALE FPN
# =============================================================================

# -----------------------------------------------------------------------------
# Baseline Architecture Components (preserved for reference and comparison)
# -----------------------------------------------------------------------------

class DilatedBottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_ch, mid_ch, dilation, projection=False):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.shortcut = (nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
                         if projection or in_ch != out_ch else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class DilatedStage(nn.Module):
    def __init__(self, in_ch, mid_ch, dilation, num_blocks=3):
        super().__init__()
        blocks = [DilatedBottleneck(in_ch, mid_ch, dilation, projection=True)]
        out_ch = mid_ch * 4
        for _ in range(num_blocks - 1):
            blocks.append(DilatedBottleneck(out_ch, mid_ch, dilation))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class DeepConvDilatedBackbone(nn.Module):
    """Original DeepConv-DilatedNet backbone (retained for backward compatibility)."""
    def __init__(self):
        super().__init__()
        base = resnet50(weights=None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.stage5 = DilatedStage(1024, 256, dilation=2, num_blocks=3)
        self.stage6 = DilatedStage(1024, 256, dilation=4, num_blocks=3)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.stage5(c4)
        c6 = self.stage6(c5)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6}


class DeconvUpsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.deconv(x)))


class DeepConvFPN(nn.Module):
    """Original FPN (retained for backward compatibility)."""
    def __init__(self):
        super().__init__()
        self.lateral_c2 = nn.Conv2d(256, 256, 1)
        self.lateral_c3 = nn.Conv2d(512, 256, 1)
        self.lateral_c4 = nn.Conv2d(1024, 256, 1)
        self.lateral_c5 = nn.Conv2d(1024, 256, 1)
        self.lateral_c6 = nn.Conv2d(1024, 256, 1)
        self.up_p4_to_p3 = DeconvUpsample(256)
        self.up_p3_to_p2 = DeconvUpsample(256)
        self.smooth_p2 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth_p4 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth_p5 = nn.Conv2d(256, 256, 3, padding=1)
        self.smooth_p6 = nn.Conv2d(256, 256, 3, padding=1)

    def forward(self, features):
        p6 = self.lateral_c6(features["c6"])
        p5 = self.lateral_c5(features["c5"]) + p6
        p4 = self.lateral_c4(features["c4"]) + p5
        p3 = self.lateral_c3(features["c3"]) + self.up_p4_to_p3(p4)
        p2 = self.lateral_c2(features["c2"]) + self.up_p3_to_p2(p3)
        return {
            "p2": self.smooth_p2(p2),
            "p3": self.smooth_p3(p3),
            "p4": self.smooth_p4(p4),
            "p5": self.smooth_p5(p5),
            "p6": self.smooth_p6(p6),
        }


class DeepConvDilatedNet(nn.Module):
    """Original DeepConvDilatedNet combination."""
    def __init__(self):
        super().__init__()
        self.backbone = DeepConvDilatedBackbone()
        self.fpn = DeepConvFPN()
        self.out_channels = 256

    def forward(self, x):
        return self.fpn(self.backbone(x))


# -----------------------------------------------------------------------------
# Improvement 2: Improved DeepConv-DilatedNet Backbone & Multi-Scale FPN
# -----------------------------------------------------------------------------

class DilatedBottleneckV2(nn.Module):
    """
    Dilated Bottleneck with optional spatial downsampling (stride=2).
    Allows deeper backbone stages to scale down spatial resolution properly.
    """
    expansion = 4

    def __init__(self, in_ch, mid_ch, dilation=1, stride=1, projection=False):
        super().__init__()
        out_ch = mid_ch * self.expansion
        # 1x1 conv
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(mid_ch)
        # 3x3 dilated conv with optional stride
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, stride=stride,
                               padding=dilation, dilation=dilation, bias=False)
        self.bn2   = nn.BatchNorm2d(mid_ch)
        # 1x1 expansion conv
        self.conv3 = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_ch)

        if projection or stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class DilatedStageV2(nn.Module):
    """
    Dilated stage where the first block optionally performs downsampling (stride=2),
    followed by subsequent blocks maintaining the target spatial resolution.
    """
    def __init__(self, in_ch, mid_ch, dilation, stride=1, num_blocks=3):
        super().__init__()
        blocks = [DilatedBottleneckV2(in_ch, mid_ch, dilation=dilation,
                                      stride=stride, projection=True)]
        out_ch = mid_ch * 4
        for _ in range(num_blocks - 1):
            blocks.append(DilatedBottleneckV2(out_ch, mid_ch, dilation=dilation,
                                              stride=1, projection=False))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class ImprovedDeepConvDilatedBackbone(nn.Module):
    """
    Backbone with corrected spatial downsampling across deeper stages.
    For a 512 x 512 input:
      C2: 128 x 128 (256 channels)
      C3:  64 x  64 (512 channels)
      C4:  32 x  32 (1024 channels)
      C5:  16 x  16 (1024 channels, downsampled by stride 2 with dilation=2)
      C6:   8 x   8 (1024 channels, downsampled by stride 2 with dilation=4)
    """
    def __init__(self):
        super().__init__()
        base = resnet50(weights=None)
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1  # C2: 256 ch, stride 4  -> 128x128
        self.layer2  = base.layer2  # C3: 512 ch, stride 8  -> 64x64
        self.layer3  = base.layer3  # C4: 1024 ch, stride 16 -> 32x32

        # Stage 5: stride 2 downsamples 32x32 -> 16x16 with dilation=2
        self.stage5  = DilatedStageV2(1024, 256, dilation=2, stride=2, num_blocks=3)
        # Stage 6: stride 2 downsamples 16x16 -> 8x8 with dilation=4
        self.stage6  = DilatedStageV2(1024, 256, dilation=4, stride=2, num_blocks=3)

    def forward(self, x):
        x  = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.stage5(c4)
        c6 = self.stage6(c5)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6}


class FastNormalizedFusion2(nn.Module):
    """
    Lightweight learnable weighted feature fusion for 2 input feature maps.
    Fused = (w1 * feat1 + w2 * feat2) / (w1 + w2 + eps)
    where w1, w2 are learnable non-negative scalar weights initialized to 1.0.
    """
    def __init__(self, eps=1e-4):
        super().__init__()
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))

    def forward(self, feat1, feat2):
        w = F.relu(self.weights)
        norm = w[0] + w[1] + self.eps
        return (w[0] * feat1 + w[1] * feat2) / norm


class ImprovedMultiScaleFPN(nn.Module):
    """
    Improved Multi-scale FPN (Improvement 2):
      - 256 uniform feature channels.
      - 1x1 lateral convolutions mapping C2..C6 to 256 ch.
      - Lightweight learnable weighted feature fusion at each level.
      - Exact spatial bilinear upsampling matching lateral resolution.
      - 3x3 smoothing convolutions with padding=1 for all levels.
      - Produces P2, P3, P4, P5, P6.
    """
    def __init__(self, out_channels=256):
        super().__init__()
        self.out_channels = out_channels

        # 1x1 Lateral projections
        self.lateral_c2 = nn.Conv2d(256,  out_channels, 1)
        self.lateral_c3 = nn.Conv2d(512,  out_channels, 1)
        self.lateral_c4 = nn.Conv2d(1024, out_channels, 1)
        self.lateral_c5 = nn.Conv2d(1024, out_channels, 1)
        self.lateral_c6 = nn.Conv2d(1024, out_channels, 1)

        # Lightweight learnable weighted fusion units
        self.fuse_p5 = FastNormalizedFusion2()
        self.fuse_p4 = FastNormalizedFusion2()
        self.fuse_p3 = FastNormalizedFusion2()
        self.fuse_p2 = FastNormalizedFusion2()

        # 3x3 Smoothing convolutions
        self.smooth_p6 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth_p2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, features):
        c2 = features["c2"]  # 128 x 128
        c3 = features["c3"]  #  64 x  64
        c4 = features["c4"]  #  32 x  32
        c5 = features["c5"]  #  16 x  16
        c6 = features["c6"]  #   8 x   8

        # Lateral features
        lat6 = self.lateral_c6(c6)
        lat5 = self.lateral_c5(c5)
        lat4 = self.lateral_c4(c4)
        lat3 = self.lateral_c3(c3)
        lat2 = self.lateral_c2(c2)

        # Top-down pathway with exact spatial upsampling and learnable weighted fusion
        p6_raw = lat6
        up_p6  = F.interpolate(p6_raw, size=lat5.shape[-2:], mode="bilinear", align_corners=False)
        p5_raw = self.fuse_p5(lat5, up_p6)

        up_p5  = F.interpolate(p5_raw, size=lat4.shape[-2:], mode="bilinear", align_corners=False)
        p4_raw = self.fuse_p4(lat4, up_p5)

        up_p4  = F.interpolate(p4_raw, size=lat3.shape[-2:], mode="bilinear", align_corners=False)
        p3_raw = self.fuse_p3(lat3, up_p4)

        up_p3  = F.interpolate(p3_raw, size=lat2.shape[-2:], mode="bilinear", align_corners=False)
        p2_raw = self.fuse_p2(lat2, up_p3)

        # 3x3 Smoothing
        return {
            "p2": self.smooth_p2(p2_raw),
            "p3": self.smooth_p3(p3_raw),
            "p4": self.smooth_p4(p4_raw),
            "p5": self.smooth_p5(p5_raw),
            "p6": self.smooth_p6(p6_raw),
        }


class ImprovedDeepConvDilatedNet(nn.Module):
    """Integrated Improved Backbone + Improved Multi-scale FPN."""
    def __init__(self):
        super().__init__()
        self.backbone = ImprovedDeepConvDilatedBackbone()
        self.fpn = ImprovedMultiScaleFPN(out_channels=256)
        self.out_channels = 256

    def forward(self, x):
        return self.fpn(self.backbone(x))


def build_model(device, architecture="improved",
                rpn_pre_nms_train=RPN_PRE_NMS_TRAIN,
                rpn_post_nms_train=RPN_POST_NMS_TRAIN,
                rpn_pre_nms_test=RPN_PRE_NMS_TEST,
                rpn_post_nms_test=RPN_POST_NMS_TEST):
    """
    Build Faster R-CNN with chosen backbone architecture and 5-scale AnchorGenerator.
    """
    if architecture == "improved":
        backbone_net = ImprovedDeepConvDilatedNet()
    elif architecture == "baseline":
        backbone_net = DeepConvDilatedNet()
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    # 5 matching feature levels for P2, P3, P4, P5, P6
    anchor_gen = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.5, 1.0, 1.5),) * 5,
    )

    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["p2", "p3", "p4", "p5", "p6"],
        output_size=7,
        sampling_ratio=2,
    )

    model = FasterRCNN(
        backbone=backbone_net,
        num_classes=2,
        rpn_anchor_generator=anchor_gen,
        box_roi_pool=roi_pooler,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
        rpn_pre_nms_top_n_train=rpn_pre_nms_train,
        rpn_post_nms_top_n_train=rpn_post_nms_train,
        rpn_pre_nms_top_n_test=rpn_pre_nms_test,
        rpn_post_nms_top_n_test=rpn_post_nms_test,
    )
    return model.to(device)


# %%
# =============================================================================
# CELL 6 — SOFT-NMS, METRICS & EVALUATION PIPELINE
# =============================================================================

def soft_nms(boxes, scores, sigma=0.5, Nt=0.3, threshold=0.001, method=2):
    """
    Soft Non-Maximum Suppression (Soft-NMS).
    Decays confidence scores of overlapping bounding boxes instead of discarding them.
    method: 1 = linear, 2 = gaussian, other = hard-nms
    """
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    boxes  = boxes.copy()
    scores = scores.copy()
    N      = boxes.shape[0]

    for i in range(N):
        maxpos = scores[i:N].argmax() + i
        boxes[[i, maxpos]]  = boxes[[maxpos, i]]
        scores[[i, maxpos]] = scores[[maxpos, i]]

        xx1 = np.maximum(boxes[i, 0], boxes[i + 1:N, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[i + 1:N, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[i + 1:N, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[i + 1:N, 3])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        area_i = (boxes[i, 2] - boxes[i, 0] + 1) * (boxes[i, 3] - boxes[i, 1] + 1)
        area_j = (boxes[i + 1:N, 2] - boxes[i + 1:N, 0] + 1) * (boxes[i + 1:N, 3] - boxes[i + 1:N, 1] + 1)
        ovr = inter / np.maximum(area_i + area_j - inter, np.finfo(np.float32).eps)

        if method == 1:
            weight = np.ones_like(ovr)
            weight[ovr > Nt] = 1.0 - ovr[ovr > Nt]
        elif method == 2:
            weight = np.exp(-(ovr * ovr) / sigma)
        else:
            weight = np.ones_like(ovr)
            weight[ovr > Nt] = 0.0

        scores[i + 1:N] *= weight

    keep = scores >= threshold
    return boxes[keep], scores[keep]


def compute_iou(box1, box2):
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    denom = area1 + area2 - inter
    return inter / denom if denom > 0 else 0.0


def calculate_ap(rec, prec):
    """Calculate Pascal VOC / COCO style 11-point or continuous interpolated AP."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_dataset(model, dataset, device, score_threshold=0.001, desc="Evaluating"):
    """
    Run evaluation on a dataset partition (validation or test).
    Handles:
      - Multiple ground-truth boxes per image.
      - Negative images (images with no pneumonia boxes).
      - Duplicate predictions (matched only once; remainder are FPs).
      - Image-specific IoU matching.
      - Low confidence threshold (0.001) for accurate PR curve and AP calculation.
    """
    model.eval()
    all_predictions = []
    all_ground_truths = []
    stats = {
        "total_images": len(dataset),
        "total_gt_boxes": 0,
        "total_raw_preds": 0,
        "total_soft_nms_preds": 0,
    }
    per_image_results = {}

    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc=desc, leave=False):
            image, target = dataset[i]
            pid = dataset.patient_ids[i]
            gt_boxes = target["boxes"].numpy()
            stats["total_gt_boxes"] += len(gt_boxes)

            for gt in gt_boxes:
                all_ground_truths.append({
                    "image_id": i,
                    "box": gt.copy(),
                    "used": False,
                })

            # Inference (physical batch size 1)
            img_tensor = image.to(device)
            pred = model([img_tensor])[0]

            raw_boxes  = pred["boxes"].cpu().numpy()
            raw_scores = pred["scores"].cpu().numpy()
            raw_labels = pred["labels"].cpu().numpy()

            # Filter for pneumonia foreground class (label == 1)
            fg_mask = (raw_labels == 1)
            raw_boxes = raw_boxes[fg_mask]
            raw_scores = raw_scores[fg_mask]
            stats["total_raw_preds"] += len(raw_boxes)

            # Soft-NMS post-processing
            nms_boxes, nms_scores = soft_nms(
                raw_boxes, raw_scores, sigma=0.5, Nt=0.3, threshold=score_threshold, method=2
            )
            stats["total_soft_nms_preds"] += len(nms_boxes)

            best_sc = float(nms_scores.max()) if len(nms_scores) > 0 else 0.0
            for box, sc in zip(nms_boxes, nms_scores):
                all_predictions.append({
                    "image_id": i,
                    "box": box,
                    "score": float(sc),
                })

            per_image_results[i] = {
                "pid": pid,
                "best_score": best_sc,
                "has_gt": len(gt_boxes) > 0,
                "gt_boxes": gt_boxes,
                "nms_boxes": nms_boxes,
                "nms_scores": nms_scores,
            }

    # Calculate AP across thresholds: 0.4, 0.5, 0.6, 0.7
    all_predictions.sort(key=lambda x: x["score"], reverse=True)
    ap_results = {}

    for thresh in [0.4, 0.5, 0.6, 0.7]:
        # Reset matched flags
        for gt in all_ground_truths:
            gt["used"] = False

        tp = np.zeros(len(all_predictions), dtype=np.float64)
        fp = np.zeros(len(all_predictions), dtype=np.float64)

        for d, pred in enumerate(all_predictions):
            ovmax = -1.0
            jmax  = -1
            for j, gt in enumerate(all_ground_truths):
                if gt["image_id"] == pred["image_id"]:
                    iou = compute_iou(pred["box"], gt["box"])
                    if iou > ovmax:
                        ovmax = iou
                        jmax  = j

            if ovmax >= thresh and jmax >= 0:
                if not all_ground_truths[jmax]["used"]:
                    tp[d] = 1.0
                    all_ground_truths[jmax]["used"] = True
                else:
                    fp[d] = 1.0  # Duplicate prediction on already-matched GT
            else:
                fp[d] = 1.0      # False positive (low IoU or negative image)

        fp_c = np.cumsum(fp)
        tp_c = np.cumsum(tp)
        total_gt = float(stats["total_gt_boxes"])
        rec  = tp_c / total_gt if total_gt > 0 else np.zeros_like(tp_c)
        prec = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
        ap_results[f"AP@{thresh}"] = calculate_ap(rec, prec)

    mAP = float(np.mean(list(ap_results.values())))
    ap_results["mAP"] = mAP
    ap_results["total_gt_boxes"] = stats["total_gt_boxes"]
    ap_results["total_predictions"] = len(all_predictions)

    return ap_results, per_image_results


def run_evaluation(detector=None, test_dataset=None, device=None,
                   num_samples=5, score_threshold=0.15, cached_data=None,
                   show_gradcam=True):
    """
    Interactive JupyterLab evaluation and visualization function.
    Supports cached inference results (cached_data) for instant re-runs with different thresholds!
    Renders Ground Truth boxes (green), Predicted detections (red), and Grad-CAM heatmaps inline.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    if device is None:
        device = DEVICE

    if detector is None and cached_data is None:
        detector = build_model(device, architecture="improved")
        ckpt_path = os.path.join(CHECKPOINT_DIR, "best.pth")
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(CHECKPOINT_DIR, "latest.pth")
        if os.path.exists(ckpt_path):
            print(f"[EVAL] Loading checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            detector.load_state_dict(ckpt["model_state_dict"])
            print(f"[EVAL] Checkpoint loaded (Epoch {ckpt.get('epoch', '?') + 1}, Step {ckpt.get('global_step', '?')})")
        else:
            print("[WARN] No checkpoint found in checkpoints/phase3/. Evaluating with uninitialized weights.")
        detector.eval()

    if test_dataset is None:
        labels_df = pd.read_csv(LABEL_PATH)
        test_split_path = os.path.join(DATA_DIR, "splits", "test_ids.csv")
        if os.path.exists(test_split_path):
            test_ids = pd.read_csv(test_split_path)["patientId"].values[:TEST_SUBSET]
        else:
            _, _, test_ids = setup_data_splits(labels_df)
        test_dataset = PneumoniaDatasetV2(test_ids, labels_df, IMAGE_DIR, IMAGE_SIZE, train=False)

    # =========================================================================
    # STEP 1: Run Inference OR Load from Cache
    # =========================================================================
    if cached_data is not None:
        print("\n[FAST MODE] Using cached inference results. Skipping re-computation!")
    else:
        print(f"\nRunning Full Evaluation Inference on {len(test_dataset)} test images...")
        ap_results, per_image_results = evaluate_dataset(
            detector, test_dataset, device, score_threshold=0.001, desc="Inference"
        )
        cached_data = {
            "ap_results": ap_results,
            "per_image_results": per_image_results,
            "test_dataset": test_dataset,
        }

    ap_results = cached_data["ap_results"]
    per_image_results = cached_data["per_image_results"]

    # =========================================================================
    # STEP 2: Calculate & Print AP Metrics vs Original Paper
    # =========================================================================
    paper_metrics = {
        "AP@0.4": 0.6849,
        "AP@0.5": 0.4940,
        "AP@0.6": 0.2863,
        "AP@0.7": 0.1040,
        "mAP": 0.3923,
    }
    print("\n" + "=" * 72)
    print("  PHASE 3 EVALUATION METRICS (512x512 TEST SUBSET)")
    print("=" * 72)
    print(f"{'Metric':<12} | {'Paper (Original)':<18} | {'Our Phase 3 Model':<18} | {'Difference':<12}")
    print("-" * 72)
    for t in [0.4, 0.5, 0.6, 0.7]:
        k = f"AP@{t}"
        diff = ap_results[k] - paper_metrics[k]
        print(f"{k:<12} | {paper_metrics[k]:<18.4f} | {ap_results[k]:<18.4f} | {diff:+.4f}")
    diff_map = ap_results["mAP"] - paper_metrics["mAP"]
    print(f"{'mAP':<12} | {paper_metrics['mAP']:<18.4f} | {ap_results['mAP']:<18.4f} | {diff_map:+.4f}")
    print("=" * 72)

    # =========================================================================
    # STEP 3: Display Visualizations Directly in JupyterLab
    # =========================================================================
    print(f"\nDisplaying top {num_samples} most confident predictions (threshold >= {score_threshold})...")
    candidates = []
    for idx, res in per_image_results.items():
        if res["has_gt"] and res["best_score"] >= score_threshold:
            candidates.append((res["best_score"], idx, res))
    candidates.sort(key=lambda x: x[0], reverse=True)

    # Fallback to non-GT images if needed
    if len(candidates) < num_samples:
        for idx, res in per_image_results.items():
            if res["best_score"] >= score_threshold and (res["best_score"], idx, res) not in candidates:
                candidates.append((res["best_score"], idx, res))
        candidates.sort(key=lambda x: x[0], reverse=True)

    gradcam_engine = None
    if show_gradcam and detector is not None:
        gradcam_engine = FasterRCNNGradCAM(detector, target_layer=detector.backbone.fpn.smooth_p4)

    display_count = min(num_samples, len(candidates))
    for rank in range(display_count):
        best_sc, idx, res = candidates[rank]
        img_tensor, target = test_dataset[idx]
        raw_img = img_tensor[0].cpu().numpy()

        ncols = 2 if (show_gradcam and gradcam_engine is not None) else 1
        fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 6.5))
        ax_det = axes[0] if ncols > 1 else axes

        # Detection plot: GT (green) and Pred (red)
        ax_det.imshow(raw_img, cmap="gray")
        for box in target["boxes"].numpy():
            x1, y1, x2, y2 = box
            ax_det.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.5, ec="#00FF00", fc="none"))
            ax_det.text(x1, max(y1 - 5, 12), "GT", color="#00FF00", fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.6))

        keep = res["nms_scores"] >= score_threshold
        for box, sc in zip(res["nms_boxes"][keep], res["nms_scores"][keep]):
            x1, y1, x2, y2 = box
            ax_det.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--"))
            ax_det.text(x1, min(y2 + 14, IMAGE_SIZE - 5), f"{sc:.2f}", color="#FF2222", fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.6))

        ax_det.set_title(f"Patient {res['pid']} | GT: {len(target['boxes'])} | Preds (>{score_threshold}): {keep.sum()}", fontsize=10)
        ax_det.axis("off")

        # Grad-CAM heatmap plot
        if ncols > 1:
            ax_cam = axes[1]
            cam_map, top_sc, is_valid = gradcam_engine.generate_cam(img_tensor, device=device)
            cam_uint8 = np.uint8(255 * cam_map)
            heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB) / 255.0
            img_3ch = np.stack([raw_img, raw_img, raw_img], axis=-1)
            overlay = np.clip(0.60 * img_3ch + 0.40 * heatmap_rgb, 0.0, 1.0)
            ax_cam.imshow(overlay)

            for box in target["boxes"].numpy():
                x1, y1, x2, y2 = box
                ax_cam.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#00FF00", fc="none"))
            for box, sc in zip(res["nms_boxes"][keep], res["nms_scores"][keep]):
                x1, y1, x2, y2 = box
                ax_cam.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--"))

            ax_cam.set_title(f"Grad-CAM Heatmap (P4) | Attributed Score: {top_sc:.2f}", fontsize=10)
            ax_cam.axis("off")

        plt.tight_layout()
        plt.show()

    if gradcam_engine:
        gradcam_engine.remove_hooks()

    return cached_data


# %%
# =============================================================================
# CELL 7 — ATOMIC CHECKPOINTING & AUTOMATIC STATE RECOVERY
# =============================================================================

def get_random_states():
    """Capture all random generator states for exact reproducibility."""
    return {
        "python": random.getstate(),
        "numpy":  np.random.get_state(),
        "torch":  torch.get_rng_state(),
        "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_random_states(states):
    """Restore all random generator states."""
    if not states:
        return
    try:
        if "python" in states and states["python"] is not None:
            random.setstate(states["python"])
        if "numpy" in states and states["numpy"] is not None:
            np.random.set_state(states["numpy"])
        if "torch" in states and states["torch"] is not None:
            torch.set_rng_state(states["torch"])
        if "cuda" in states and states["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["cuda"])
    except Exception as e:
        print(f"[WARN] Failed to fully restore random states: {e}")


def save_checkpoint_atomic(state_dict, filepath):
    """
    Atomically save checkpoint to prevent corruptions during sudden aborts.
    Writes to a temporary file in the same directory then uses os.replace.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    temp_path = filepath + f".tmp.{os.getpid()}"
    torch.save(state_dict, temp_path)
    os.replace(temp_path, filepath)


def try_load_latest_checkpoint(checkpoint_dir, model, optimizer=None, scheduler=None,
                               scaler=None, device=DEVICE, expected_arch="improved"):
    """
    Inspect checkpoint_dir for 'latest.pth'. If found and compatible, restore state.
    Returns: (start_epoch, global_step, best_val_map, history, restored_bool)
    """
    latest_path = os.path.join(checkpoint_dir, "latest.pth")
    if not os.path.exists(latest_path):
        print("[CHECKPOINT] No existing checkpoint found. Starting fresh training.")
        return 0, 0, 0.0, [], False

    print(f"[CHECKPOINT] Found existing checkpoint: {latest_path}")
    try:
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)

        # Architecture compatibility check
        ckpt_arch = ckpt.get("architecture", "baseline")
        if ckpt_arch != expected_arch:
            print(f"[WARN] Checkpoint architecture '{ckpt_arch}' does not match expected '{expected_arch}'.")
            print("[WARN] Skipping resume to prevent parameter shape mismatches.")
            return 0, 0, 0.0, [], False

        # Load model weights
        model.load_state_dict(ckpt["model_state_dict"])
        print("[CHECKPOINT] Model weights restored successfully.")

        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print("[CHECKPOINT] Optimizer state restored.")

        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            print("[CHECKPOINT] LR Scheduler state restored.")

        if scaler is not None and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            print("[CHECKPOINT] AMP GradScaler state restored.")

        if "random_states" in ckpt:
            set_random_states(ckpt["random_states"])

        start_epoch  = ckpt.get("epoch", 0) + 1  # Resume at next incomplete epoch
        global_step  = ckpt.get("global_step", 0)
        best_val_map = ckpt.get("best_val_map", 0.0)
        history      = ckpt.get("history", [])

        print(f"[CHECKPOINT] Resumed at Epoch {start_epoch}, Step {global_step}, Best mAP={best_val_map:.4f}")
        return start_epoch, global_step, best_val_map, history, True

    except Exception as e:
        print(f"[ERROR] Failed to load checkpoint: {e}. Starting fresh training.")
        return 0, 0, 0.0, [], False


# %%
# =============================================================================
# CELL 8 — PRE-FLIGHT VERIFICATION SUITE (TESTS 1 TO 9)
# =============================================================================

def run_preflight_checks(train_dataset, val_dataset, device=DEVICE):
    """
    Executes Tests 1 to 9 before training to ensure strict execution safety.
    Returns True if all 9 tests pass.
    """
    print("\n" + "=" * 70)
    print("  PHASE 3 PRE-FLIGHT VERIFICATION SUITE (TESTS 1 TO 9)")
    print("=" * 70)
    passed_tests = 0
    total_tests = 9

    # -------------------------------------------------------------------------
    # TEST 1: Dataset Verification
    # -------------------------------------------------------------------------
    try:
        print("[TEST 1/9] Verifying Dataset pipeline & DICOM decoding ...")
        assert len(train_dataset) > 0, "Train dataset is empty"
        img, target = train_dataset[0]
        assert isinstance(img, torch.Tensor), "Image is not a torch.Tensor"
        assert img.shape == (3, IMAGE_SIZE, IMAGE_SIZE), f"Image shape mismatch: {img.shape}"
        assert img.dtype == torch.float32, f"Image dtype mismatch: {img.dtype}"
        assert 0.0 <= img.min() and img.max() <= 1.0, "Image pixel values not in [0, 1]"
        for k in ["boxes", "labels", "image_id", "area", "iscrowd"]:
            assert k in target, f"Missing target key: {k}"
        print("  -> [PASS] Dataset loads correctly and formats tensors properly.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 1 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 2: Augmentation & Bounding Box Validation
    # -------------------------------------------------------------------------
    try:
        print("[TEST 2/9] Verifying Phase 3 Enhanced Data Augmentation ...")
        mock_img = (np.random.rand(IMAGE_SIZE, IMAGE_SIZE) * 255).astype(np.uint8)
        mock_boxes = np.array([[50.0, 60.0, 200.0, 220.0],
                               [250.0, 260.0, 400.0, 450.0]], dtype=np.float32)

        for _ in range(10):
            aug_img, aug_boxes = apply_phase3_augmentation(
                mock_img, mock_boxes, IMAGE_SIZE, IMAGE_SIZE
            )
            assert aug_img.shape == (IMAGE_SIZE, IMAGE_SIZE), "Augmented image shape altered"
            if len(aug_boxes) > 0:
                assert np.all(aug_boxes[:, 0] >= 0) and np.all(aug_boxes[:, 2] <= IMAGE_SIZE), \
                    "Box X out of bounds after augmentation"
                assert np.all(aug_boxes[:, 1] >= 0) and np.all(aug_boxes[:, 3] <= IMAGE_SIZE), \
                    "Box Y out of bounds after augmentation"
                assert np.all(aug_boxes[:, 2] > aug_boxes[:, 0]), "Invalid box width after augmentation"
                assert np.all(aug_boxes[:, 3] > aug_boxes[:, 1]), "Invalid box height after augmentation"

        # Check negative image handling (empty boxes)
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        aug_img_neg, aug_boxes_neg = apply_phase3_augmentation(
            mock_img, empty_boxes, IMAGE_SIZE, IMAGE_SIZE
        )
        assert len(aug_boxes_neg) == 0, "Negative image produced non-empty boxes"
        print("  -> [PASS] Augmentation preserves valid coordinates and handles negative images.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 2 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 3: Backbone & FPN Shape Validation (Improvement 2)
    # -------------------------------------------------------------------------
    try:
        print("[TEST 3/9] Verifying Improved Backbone & Multi-Scale FPN Shapes ...")
        improved_net = ImprovedDeepConvDilatedNet().to(device)
        improved_net.eval()
        dummy_in = torch.randn(1, 3, 512, 512, device=device)

        with torch.no_grad():
            bb_feats = improved_net.backbone(dummy_in)
            fpn_feats = improved_net.fpn(bb_feats)

        # Expected backbone output resolutions for 512x512
        expected_bb = {
            "c2": (1, 256, 128, 128),
            "c3": (1, 512, 64, 64),
            "c4": (1, 1024, 32, 32),
            "c5": (1, 1024, 16, 16),
            "c6": (1, 1024, 8, 8),
        }
        for k, exp_shape in expected_bb.items():
            act_shape = tuple(bb_feats[k].shape)
            assert act_shape == exp_shape, f"Backbone {k} shape mismatch: expected {exp_shape}, got {act_shape}"

        # Expected FPN output resolutions for 512x512 with 256 channels
        expected_fpn = {
            "p2": (1, 256, 128, 128),
            "p3": (1, 256, 64, 64),
            "p4": (1, 256, 32, 32),
            "p5": (1, 256, 16, 16),
            "p6": (1, 256, 8, 8),
        }
        for k, exp_shape in expected_fpn.items():
            act_shape = tuple(fpn_feats[k].shape)
            assert act_shape == exp_shape, f"FPN {k} shape mismatch: expected {exp_shape}, got {act_shape}"

        del improved_net, dummy_in, bb_feats, fpn_feats
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print("  -> [PASS] Backbone downsampling and FPN levels (P2-P6) match target resolutions.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 3 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 4: Real-Image Forward Pass
    # -------------------------------------------------------------------------
    test_model = build_model(device, architecture="improved")
    test_model.train()
    img, target = train_dataset[0]
    # Ensure at least one mock box for loss calculation test if image 0 is negative
    if len(target["boxes"]) == 0:
        target["boxes"] = torch.tensor([[100.0, 100.0, 200.0, 200.0]], dtype=torch.float32)
        target["labels"] = torch.tensor([1], dtype=torch.int64)

    images = [img.to(device)]
    targets = [{k: v.to(device) for k, v in target.items()}]

    try:
        print("[TEST 4/9] Verifying Real-Image Forward Pass (Training Mode) ...")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss_dict = test_model(images, targets)
        assert isinstance(loss_dict, dict), "Forward pass did not return loss dictionary"
        print("  -> [PASS] Real-image forward pass executed successfully.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 4 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 5: Faster R-CNN Loss Verification
    # -------------------------------------------------------------------------
    try:
        print("[TEST 5/9] Verifying Faster R-CNN Loss Outputs ...")
        expected_losses = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]
        for loss_key in expected_losses:
            assert loss_key in loss_dict, f"Missing expected loss component: {loss_key}"
            val = loss_dict[loss_key].item()
            assert math.isfinite(val), f"Loss {loss_key} is non-finite: {val}"
        total_loss = sum(loss for loss in loss_dict.values())
        assert math.isfinite(total_loss.item()), f"Total loss is non-finite: {total_loss.item()}"
        print(f"  -> [PASS] All 4 Faster R-CNN loss components are finite. Total={total_loss.item():.4f}")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 5 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 6: Backward Propagation Test (AMP FP16)
    # -------------------------------------------------------------------------
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    try:
        print("[TEST 6/9] Verifying Backward Propagation & AMP FP16 Gradient Scaling ...")
        scaler.scale(total_loss).backward()
        # Verify gradients exist in model parameters
        has_grads = any(p.grad is not None for p in test_model.parameters() if p.requires_grad)
        assert has_grads, "No gradients computed after backward pass"
        print("  -> [PASS] Backward pass with GradScaler completed successfully.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 6 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 7: Optimizer Update & Gradient Clipping Test
    # -------------------------------------------------------------------------
    test_optimizer = torch.optim.SGD(test_model.parameters(), lr=LEARNING_RATE,
                                     momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    try:
        print("[TEST 7/9] Verifying Optimizer Unscaling, Clipping & Step ...")
        scaler.unscale_(test_optimizer)
        norm = torch.nn.utils.clip_grad_norm_(test_model.parameters(), max_norm=GRAD_CLIP_NORM)
        assert math.isfinite(norm.item() if isinstance(norm, torch.Tensor) else norm), "Gradient norm is non-finite"
        scaler.step(test_optimizer)
        scaler.update()
        test_optimizer.zero_grad(set_to_none=True)
        # Verify grad cleared to None
        all_cleared = all(p.grad is None for p in test_model.parameters())
        assert all_cleared, "zero_grad(set_to_none=True) did not clear gradients"
        print(f"  -> [PASS] Optimizer updated cleanly. Gradient norm={float(norm):.4f}")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 7 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 8: Atomic Checkpoint Save & Reload Test
    # -------------------------------------------------------------------------
    try:
        print("[TEST 8/9] Verifying Atomic Checkpoint Serialization & Reload ...")
        test_ckpt_path = os.path.join(CHECKPOINT_DIR, "preflight_test.pth")
        dummy_state = {
            "architecture": "improved",
            "epoch": 0,
            "global_step": 1,
            "model_state_dict": test_model.state_dict(),
            "best_val_map": 0.5,
        }
        save_checkpoint_atomic(dummy_state, test_ckpt_path)
        assert os.path.exists(test_ckpt_path), "Checkpoint file was not written"

        loaded = torch.load(test_ckpt_path, map_location=device, weights_only=False)
        assert loaded["epoch"] == 0 and loaded["best_val_map"] == 0.5, "Loaded state mismatch"
        os.remove(test_ckpt_path)
        print("  -> [PASS] Atomic checkpointing and restoration verified.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 8 failed: {e}")
        return False

    # -------------------------------------------------------------------------
    # TEST 9: Inference & Soft-NMS Output Verification
    # -------------------------------------------------------------------------
    try:
        print("[TEST 9/9] Verifying Inference Mode & Soft-NMS Post-Processing ...")
        test_model.eval()
        with torch.no_grad():
            preds = test_model([img.to(device)])[0]
        assert "boxes" in preds and "scores" in preds and "labels" in preds
        b = preds["boxes"].cpu().numpy()
        s = preds["scores"].cpu().numpy()
        nms_b, nms_s = soft_nms(b, s, sigma=0.5, Nt=0.3, threshold=0.001)
        assert len(nms_b) == len(nms_s), "Soft-NMS boxes and scores length mismatch"
        print("  -> [PASS] Evaluation inference and Soft-NMS output validated.")
        passed_tests += 1
    except Exception as e:
        print(f"  -> [FAIL] Test 9 failed: {e}")
        return False

    del test_model, test_optimizer, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=" * 70)
    print(f"  ALL {passed_tests}/{total_tests} PRE-FLIGHT TESTS PASSED SUCCESSFULLY!")
    print("=" * 70 + "\n")
    return True


# %%
# =============================================================================
# CELL 9 — TEST 10: THROUGHPUT BENCHMARKING & DYNAMIC RUNTIME BUDGETING
# =============================================================================

def run_throughput_benchmark(train_loader, device=DEVICE,
                             warmup_iters=BENCH_WARMUP_ITERS,
                             measure_iters=BENCH_MEASURE_ITERS,
                             target_epochs=MAX_EPOCHS,
                             max_train_size=MAX_TRAIN_SUBSET):
    """
    Test 10: Performs real training throughput benchmarking to enforce strict 6-hour runtime.
    Measures end-to-end execution:
      - DICOM retrieval and augmentation
      - Device transfer
      - AMP forward pass & Faster R-CNN loss
      - Gradient scaling & backpropagation
      - Gradient unscaling, clipping & optimizer step
    Uses torch.cuda.synchronize() for precise wall-clock timing.
    Dynamically adjusts training subset size and epoch count to stay within 4h15m training budget.
    """
    print("\n" + "=" * 70)
    print("  TEST 10: ACTUAL THROUGHPUT BENCHMARK & RUNTIME BUDGETING")
    print("=" * 70)

    bench_model = build_model(device, architecture="improved")
    bench_model.train()
    optimizer = torch.optim.SGD(bench_model.parameters(), lr=LEARNING_RATE,
                                momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    data_iter = iter(train_loader)
    total_needed = warmup_iters + measure_iters

    # ---- 1. Warm-up Phase --------------------------------------------------
    print(f"[BENCHMARK] Executing {warmup_iters} warm-up iterations ...")
    for _ in range(warmup_iters):
        try:
            images, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            images, targets = next(data_iter)

        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss_dict = bench_model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(bench_model.parameters(), max_norm=GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()

    # ---- 2. Measured Phase -------------------------------------------------
    print(f"[BENCHMARK] Measuring execution time over {measure_iters} iterations ...")
    start_time = time.perf_counter()

    for _ in range(measure_iters):
        try:
            images, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            images, targets = next(data_iter)

        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss_dict = bench_model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(bench_model.parameters(), max_norm=GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time
    sec_per_img = elapsed / measure_iters
    img_per_sec = 1.0 / sec_per_img if sec_per_img > 0 else 0.0

    print(f"\n[BENCHMARK RESULT]")
    print(f"  • Throughput        : {img_per_sec:.2f} images/second ({sec_per_img:.4f} s/image)")
    print(f"  • Max Train Budget  : {TRAIN_BUDGET / 3600:.2f} hours ({TRAIN_BUDGET} s)")
    print(f"  • Safety Margin     : {RUNTIME_MARGIN * 100:.0f}%")

    # ---- 3. Budget Analysis & Dynamic Reduction ----------------------------
    # Time with 20% margin: Time = N_images * E_epochs * sec_per_img * (1 + RUNTIME_MARGIN)
    time_factor = sec_per_img * (1.0 + RUNTIME_MARGIN)

    est_full_time = max_train_size * target_epochs * time_factor
    print(f"  • Projected Time for {max_train_size} images x {target_epochs} epochs: {est_full_time / 3600:.2f} hours")

    final_train_size = max_train_size
    final_epochs     = target_epochs

    if est_full_time <= TRAIN_BUDGET:
        print(f"  [DECISION] Full budget fits safely! Keeping {max_train_size} images and {target_epochs} epochs.")
    else:
        print(f"  [DECISION] Full run exceeds {TRAIN_BUDGET/3600:.2f}h. Dynamically adjusting...")
        # Rule: Prefer reducing training subset before reducing epochs
        max_images_for_epochs = int(TRAIN_BUDGET / (target_epochs * time_factor))

        if max_images_for_epochs >= 800:
            final_train_size = max_images_for_epochs
            final_epochs     = target_epochs
            print(f"  -> Reduced training subset to {final_train_size} images across {final_epochs} epochs.")
        else:
            # If subset becomes too small, reduce to 2 epochs
            final_epochs = 2
            final_train_size = min(max_train_size, int(TRAIN_BUDGET / (final_epochs * time_factor)))
            print(f"  -> Adjusted to {final_epochs} epochs with {final_train_size} images.")

    planned_total_time = final_train_size * final_epochs * time_factor
    print(f"  • Planned Training Duration: {planned_total_time / 3600:.2f} hours (Margin applied)")

    del bench_model, optimizer, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "sec_per_img": sec_per_img,
        "img_per_sec": img_per_sec,
        "final_train_size": final_train_size,
        "final_epochs": final_epochs,
        "planned_train_seconds": planned_total_time,
    }


# %%
# =============================================================================
# CELL 10 — MEMORY-SAFE TRAINING LOOP WITH AMP FP16 & DYNAMIC BUDGETING
# =============================================================================

def train_phase3(model, train_loader, val_dataset, device=DEVICE,
                 num_epochs=MAX_EPOCHS,
                 grad_accum_steps=GRAD_ACCUMULATION,
                 max_train_budget=TRAIN_BUDGET,
                 sec_per_img_est=0.15):
    """
    Phase 3 Memory-Safe Training Loop:
      - Physical batch size 1 with Gradient Accumulation = 2 (Effective batch size = 2).
      - CUDA Automatic Mixed Precision (AMP) with FP16.
      - Gradient unscaling prior to torch.nn.utils.clip_grad_norm_ (5.0).
      - optimizer.zero_grad(set_to_none=True).
      - Finite loss and gradient sanity assertions.
      - Dynamic runtime budget guard before starting each epoch.
      - Atomic checkpointing: latest.pth, best.pth, and step checkpoints every 200 updates.
      - Comprehensive training history tracking and loss/mAP curve plotting.
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    total_images_per_epoch = len(train_loader.dataset)
    total_optimizer_steps = (total_images_per_epoch // grad_accum_steps) * num_epochs

    # Cosine Annealing with minimum learning rate 1e-5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_optimizer_steps, 1), eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Attempt automatic recovery from latest checkpoint
    start_epoch, global_step, best_val_map, history, resumed = try_load_latest_checkpoint(
        CHECKPOINT_DIR, model, optimizer, scheduler, scaler, device=device, expected_arch="improved"
    )

    if start_epoch >= num_epochs:
        print(f"[TRAIN] Checkpoint shows all {num_epochs} epochs already completed.")
        return model, history, best_val_map

    print("\n" + "=" * 70)
    print(f"  LAUNCHING PHASE 3 TRAINING ({num_epochs} Epochs, Accumulation={grad_accum_steps})")
    print(f"  Train samples: {total_images_per_epoch} | Validation samples: {len(val_dataset)}")
    print("=" * 70)

    train_start_wall = time.time()
    accumulated_loss = 0.0
    accumulated_loss_components = {}
    running_step_losses = []

    try:
        for epoch in range(start_epoch, num_epochs):
            # Budget check: Estimate whether next epoch fits in remaining training budget
            elapsed_training = time.time() - train_start_wall
            remaining_train_time = max_train_budget - elapsed_training
            est_epoch_time = total_images_per_epoch * sec_per_img_est * (1.0 + RUNTIME_MARGIN)

            if epoch > start_epoch and remaining_train_time < est_epoch_time:
                print(f"\n[BUDGET ALERT] Remaining time ({remaining_train_time/60:.1f} min) is less than "
                      f"estimated epoch duration ({est_epoch_time/60:.1f} min).")
                print("[BUDGET ALERT] Halting training safely to preserve time for evaluation & Grad-CAM.")
                break

            print(f"\n>>> Epoch {epoch + 1}/{num_epochs} [Remaining Budget: {remaining_train_time/3600:.2f}h] <<<")
            model.train()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss_total = 0.0
            epoch_loss_cls   = 0.0
            epoch_loss_box   = 0.0
            epoch_loss_obj   = 0.0
            epoch_loss_rpn   = 0.0
            num_batches      = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=True)
            for batch_idx, (images, targets) in enumerate(pbar):
                images = [im.to(device) for im in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                # Mixed-Precision Forward Pass
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss_dict = model(images, targets)
                    batch_loss = sum(loss for loss in loss_dict.values())
                    # Scale for accumulation
                    loss_scaled = batch_loss / grad_accum_steps

                # Finite loss check
                if not torch.isfinite(batch_loss):
                    raise FloatingPointError(f"Non-finite loss detected at Epoch {epoch+1}, Step {global_step}: {batch_loss.item()}")

                # Mixed-Precision Backpropagation
                scaler.scale(loss_scaled).backward()

                # Accumulate logs
                batch_loss_val = float(batch_loss.item())
                epoch_loss_total += batch_loss_val
                epoch_loss_cls   += float(loss_dict.get("loss_classifier", 0.0))
                epoch_loss_box   += float(loss_dict.get("loss_box_reg", 0.0))
                epoch_loss_obj   += float(loss_dict.get("loss_objectness", 0.0))
                epoch_loss_rpn   += float(loss_dict.get("loss_rpn_box_reg", 0.0))
                num_batches      += 1

                # Gradient Step every `grad_accum_steps` or at epoch end
                is_accum_step = ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
                if is_accum_step:
                    scaler.unscale_(optimizer)

                    # Finite gradient check & clipping
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                    if not math.isfinite(float(grad_norm)):
                        print(f"\n[WARN] Non-finite gradient norm ({grad_norm}) encountered. Skipping optimizer step.")
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update()
                        continue

                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    current_lr = optimizer.param_groups[0]["lr"]

                    # Periodic recovery checkpoint (~every 200 optimizer updates)
                    if global_step % CKPT_EVERY_STEPS == 0:
                        rec_state = {
                            "architecture": "improved",
                            "epoch": epoch,
                            "global_step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if scaler else None,
                            "best_val_map": best_val_map,
                            "history": history,
                            "random_states": get_random_states(),
                        }
                        step_ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{global_step}.pth")
                        save_checkpoint_atomic(rec_state, step_ckpt_path)
                        save_checkpoint_atomic(rec_state, os.path.join(CHECKPOINT_DIR, "latest.pth"))

                # Progress bar display
                pbar.set_postfix({
                    "loss": f"{batch_loss_val:.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
                })

            # End-of-Epoch Epoch Metrics
            avg_loss     = epoch_loss_total / max(num_batches, 1)
            avg_loss_cls = epoch_loss_cls / max(num_batches, 1)
            avg_loss_box = epoch_loss_box / max(num_batches, 1)
            avg_loss_obj = epoch_loss_obj / max(num_batches, 1)
            avg_loss_rpn = epoch_loss_rpn / max(num_batches, 1)

            print(f"\n[EPOCH {epoch + 1} SUMMARY] Train Loss={avg_loss:.4f} (Cls={avg_loss_cls:.4f}, Box={avg_loss_box:.4f}, Obj={avg_loss_obj:.4f}, RPN={avg_loss_rpn:.4f})")

            # ---- Validation Phase ------------------------------------------
            print(f"[EVALUATION] Running validation on {len(val_dataset)} fixed images ...")
            val_metrics, _ = evaluate_dataset(
                model, val_dataset, device, score_threshold=0.001, desc=f"Val Ep {epoch + 1}"
            )

            current_map = val_metrics["mAP"]
            print(f"  Validation mAP: {current_map:.4f} | AP@0.4: {val_metrics['AP@0.4']:.4f} | AP@0.5: {val_metrics['AP@0.5']:.4f} | AP@0.6: {val_metrics['AP@0.6']:.4f} | AP@0.7: {val_metrics['AP@0.7']:.4f}")

            # Record epoch record
            epoch_record = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": avg_loss,
                "loss_classifier": avg_loss_cls,
                "loss_box_reg": avg_loss_box,
                "loss_objectness": avg_loss_obj,
                "loss_rpn_box_reg": avg_loss_rpn,
                "val_mAP": current_map,
                "val_AP@0.4": val_metrics["AP@0.4"],
                "val_AP@0.5": val_metrics["AP@0.5"],
                "val_AP@0.6": val_metrics["AP@0.6"],
                "val_AP@0.7": val_metrics["AP@0.7"],
            }
            history.append(epoch_record)

            # Save latest checkpoint
            checkpoint_state = {
                "architecture": "improved",
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "best_val_map": max(best_val_map, current_map),
                "history": history,
                "random_states": get_random_states(),
            }
            save_checkpoint_atomic(checkpoint_state, os.path.join(CHECKPOINT_DIR, "latest.pth"))

            # Save best checkpoint if mAP improved
            if current_map > best_val_map:
                best_val_map = current_map
                save_checkpoint_atomic(checkpoint_state, os.path.join(CHECKPOINT_DIR, "best.pth"))
                print(f"  -> [NEW BEST] Validation mAP improved to {best_val_map:.4f}! Saved to best.pth")

            # Persist history and charts
            _save_history_and_plots(history)

    except torch.cuda.OutOfMemoryError as oom:
        print(f"\n[FATAL CUDA OOM] Caught out of memory error during training: {oom}")
        print("[RECOVERY] Latest valid checkpoint remains safely persisted in checkpoints/phase3/latest.pth")
        raise oom

    total_training_wall = time.time() - train_start_wall
    print("\n" + "=" * 70)
    print(f"  TRAINING COMPLETED: {len(history)} Epochs in {total_training_wall/3600:.2f} hours")
    print(f"  Best Validation mAP: {best_val_map:.4f}")
    print("=" * 70 + "\n")

    return model, history, best_val_map


def _save_history_and_plots(history):
    """Save training_history.csv, training_loss.png, and validation_map.png."""
    if not history:
        return
    df = pd.DataFrame(history)
    csv_path = os.path.join(RESULTS_DIR, "training_history.csv")
    df.to_csv(csv_path, index=False)

    # 1. Training Loss Plot
    plt.figure(figsize=(9, 5))
    plt.plot(df["epoch"], df["train_loss"], marker="o", lw=2, color="#1f77b4", label="Total Train Loss")
    if "loss_classifier" in df.columns:
        plt.plot(df["epoch"], df["loss_classifier"], "--", lw=1.5, label="Classifier Loss")
        plt.plot(df["epoch"], df["loss_box_reg"], "--", lw=1.5, label="Box Reg Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Phase 3 Faster R-CNN Training Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_loss.png"), dpi=150)
    plt.close()

    # 2. Validation mAP Plot
    plt.figure(figsize=(9, 5))
    plt.plot(df["epoch"], df["val_mAP"], marker="s", lw=2, color="#2ca02c", label="Validation mAP")
    for t in [0.4, 0.5, 0.6, 0.7]:
        col = f"val_AP@{t}"
        if col in df.columns:
            plt.plot(df["epoch"], df[col], ":", lw=1.2, label=f"AP@{t}")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title("Phase 3 Validation mAP Progression")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "validation_map.png"), dpi=150)
    plt.close()


# %%
# =============================================================================
# CELL 11 — IMPROVEMENT 3: GRAD-CAM EXPLAINABILITY & VISUALIZATION PIPELINE
# =============================================================================

class FasterRCNNGradCAM:
    """
    Grad-CAM Explainability for Faster R-CNN (Improvement 3).
    Executes as a dedicated post-training diagnostic tool.
    Extracts gradient attribution maps from real pneumonia detection scores
    with respect to multi-scale FPN feature representations.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or model.backbone.fpn.smooth_p4
        self.activations = None
        self.gradients   = None
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)
        self._hook_handles.extend([h1, h2])

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def generate_cam(self, image_tensor, device=DEVICE):
        """
        Computes Grad-CAM heatmap for the top pneumonia prediction.
        image_tensor: shape (3, H, W)
        Returns:
          cam: (H, W) numpy float array in [0, 1]
          score: float score of pneumonia detection used for backpropagation
          is_valid: bool indicating if gradients were valid
        """
        self.model.eval()
        self.activations = None
        self.gradients   = None

        img_input = image_tensor.unsqueeze(0).to(device)

        # Enable gradients for attribution
        with torch.enable_grad():
            preds = self.model(img_input)[0]
            scores = preds["scores"]
            labels = preds["labels"]
            boxes  = preds["boxes"]

            # Filter for pneumonia foreground class (label == 1)
            fg_idx = (labels == 1).nonzero(as_tuple=True)[0]

            if len(fg_idx) > 0 and len(scores) > 0:
                top_idx = fg_idx[0]
                target_score = scores[top_idx]
                target_score_val = float(target_score.item())

                # Backpropagate target detection score to get gradients at target feature map
                self.model.zero_grad()
                if target_score.grad_fn is not None:
                    target_score.backward(retain_graph=True)
                else:
                    # Fallback to sum of foreground scores
                    dummy_loss = scores[fg_idx].sum()
                    dummy_loss.backward(retain_graph=True)
            else:
                # No positive detections: probe feature activation magnitude
                target_score_val = 0.0
                if len(scores) > 0 and scores[0].grad_fn is not None:
                    scores[0].backward(retain_graph=True)

        is_valid = False
        if self.gradients is not None and self.activations is not None:
            grads = self.gradients.detach()
            acts  = self.activations.detach()

            # Verify gradient validity (finite and non-zero)
            if torch.isfinite(grads).all() and not torch.all(grads == 0):
                is_valid = True
                # Global average pooling of gradients: weights alpha_k
                alpha = grads.mean(dim=(-2, -1), keepdim=True)
                cam   = F.relu((alpha * acts).sum(dim=1, keepdim=True))
            else:
                # Fallback to mean activation energy if gradients are zeroed
                cam = acts.mean(dim=1, keepdim=True)
        elif self.activations is not None:
            acts = self.activations.detach()
            cam  = acts.mean(dim=1, keepdim=True)
        else:
            return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32), 0.0, False

        # Resize CAM to original image size
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        c_min, c_max = cam.min(), cam.max()
        if c_max > c_min:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)

        return cam, target_score_val, is_valid


def save_detection_and_gradcam_visualizations(model, test_dataset, device=DEVICE,
                                              num_visualizations=8,
                                              score_threshold=0.15):
    """
    Produces and saves:
      1. Standard detection visualizations (GT boxes in green, predictions in red).
      2. Grad-CAM saliency heatmaps overlaid on chest X-rays.
    Saves outputs to results/phase3/detections/ and results/phase3/gradcam/.
    """
    print("\n" + "=" * 70)
    print(f"  GENERATING POST-TRAINING VISUALIZATIONS ({num_visualizations} EXAMPLES)")
    print("=" * 70)

    det_dir = os.path.join(RESULTS_DIR, "detections")
    cam_dir = os.path.join(RESULTS_DIR, "gradcam")
    os.makedirs(det_dir, exist_ok=True)
    os.makedirs(cam_dir, exist_ok=True)

    gradcam_engine = FasterRCNNGradCAM(model, target_layer=model.backbone.fpn.smooth_p4)

    # Prioritize positive samples with pneumonia GT boxes first, followed by negative controls
    pos_indices = []
    neg_indices = []
    for idx in range(len(test_dataset)):
        _, target = test_dataset[idx]
        if len(target["boxes"]) > 0:
            pos_indices.append(idx)
        else:
            neg_indices.append(idx)

    selected_indices = pos_indices[:max(num_visualizations - 2, 4)] + neg_indices[:2]
    selected_indices = selected_indices[:num_visualizations]

    saved_count = 0
    for rank, img_idx in enumerate(selected_indices):
        img_tensor, target = test_dataset[img_idx]
        pid = test_dataset.patient_ids[img_idx]
        gt_boxes = target["boxes"].numpy()
        raw_img_np = img_tensor[0].cpu().numpy()

        # Run inference
        model.eval()
        with torch.no_grad():
            pred = model([img_tensor.to(device)])[0]
            raw_b = pred["boxes"].cpu().numpy()
            raw_s = pred["scores"].cpu().numpy()
            raw_l = pred["labels"].cpu().numpy()

        # Filter for pneumonia
        fg = (raw_l == 1)
        raw_b = raw_b[fg]
        raw_s = raw_s[fg]
        nms_b, nms_s = soft_nms(raw_b, raw_s, sigma=0.5, Nt=0.3, threshold=score_threshold)

        # ---------------------------------------------------------------------
        # 1. Standard Detection Visualization
        # ---------------------------------------------------------------------
        fig, ax = plt.subplots(1, 1, figsize=(7, 7))
        ax.imshow(raw_img_np, cmap="gray")
        # Draw GT boxes in GREEN
        for box in gt_boxes:
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.5, ec="#00FF00", fc="none")
            ax.add_patch(rect)
            ax.text(x1, max(y1 - 5, 12), "GT Pneumonia", color="#00FF00", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.6))

        # Draw Predictions in RED
        for box, sc in zip(nms_b, nms_s):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--")
            ax.add_patch(rect)
            ax.text(x1, min(y2 + 14, IMAGE_SIZE - 5), f"Pred: {sc:.2f}", color="#FF2222", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.6))

        status_str = f"GT: {len(gt_boxes)} | Preds (>{score_threshold}): {len(nms_b)}"
        ax.set_title(f"Detection — Patient {pid}\n{status_str}", fontsize=11)
        ax.axis("off")
        plt.tight_layout()
        det_save_path = os.path.join(det_dir, f"sample_{rank + 1:02d}_{pid}.png")
        plt.savefig(det_save_path, dpi=150)
        plt.close(fig)

        # ---------------------------------------------------------------------
        # 2. Grad-CAM Visualization
        # ---------------------------------------------------------------------
        cam_map, top_score, is_valid = gradcam_engine.generate_cam(img_tensor, device=device)

        # Convert CAM to heatmap and overlay
        cam_uint8 = np.uint8(255 * cam_map)
        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB) / 255.0

        img_3ch = np.stack([raw_img_np, raw_img_np, raw_img_np], axis=-1)
        overlay = 0.60 * img_3ch + 0.40 * heatmap_rgb
        overlay = np.clip(overlay, 0.0, 1.0)

        fig, ax = plt.subplots(1, 1, figsize=(7, 7))
        ax.imshow(overlay)

        # Overlay GT boxes (green) and Pred boxes (red)
        for box in gt_boxes:
            x1, y1, x2, y2 = box
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.5, ec="#00FF00", fc="none"))
            ax.text(x1, max(y1 - 5, 12), "GT", color="#00FF00", fontsize=9, fontweight="bold")

        for box, sc in zip(nms_b, nms_s):
            x1, y1, x2, y2 = box
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, ec="#FF2222", fc="none", ls="--"))
            ax.text(x1, min(y2 + 14, IMAGE_SIZE - 5), f"{sc:.2f}", color="#FF2222", fontsize=9, fontweight="bold")

        valid_str = "Gradients Verified" if is_valid else "Activation Energy"
        ax.set_title(f"Grad-CAM (FPN P4) — Patient {pid}\nScore: {top_score:.3f} | {valid_str}", fontsize=11)
        ax.axis("off")
        plt.tight_layout()
        cam_save_path = os.path.join(cam_dir, f"gradcam_{rank + 1:02d}_{pid}.png")
        plt.savefig(cam_save_path, dpi=150)
        plt.close(fig)

        saved_count += 1
        print(f"  [SAVED {saved_count}/{num_visualizations}] Patient {pid} (Detections + Grad-CAM, valid={is_valid})")

    gradcam_engine.remove_hooks()
    print(f"\n[OK] All {saved_count} detection and Grad-CAM visualizations saved successfully to {RESULTS_DIR}")


# %%
# =============================================================================
# CELL 12 — MAIN EXECUTION ENTRY POINT & PIPELINE ORCHESTRATION
# =============================================================================

def main():
    """
    Main orchestration routine for Phase 3:
      1. Dataset verification and patient-level splitting.
      2. Pre-flight verification suite (Tests 1 to 9).
      3. Real throughput benchmarking & dynamic runtime budgeting (Test 10).
      4. Safe Faster R-CNN training with automatic checkpointing and recovery.
      5. Reload best checkpoint into a fresh model instance.
      6. Comprehensive test subset evaluation (AP@0.4..0.7, mAP).
      7. Post-training Grad-CAM and detection visualization generation.
      8. Persist final summary and metrics.
    """
    overall_start_time = time.time()
    print("=" * 70)
    print("  PHASE 3: FINAL MODEL OPTIMIZATION AND TRAINING PIPELINE")
    print(f"  Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Target Device: {DEVICE}")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # 1. Dataset Verification & Splits
    # -------------------------------------------------------------------------
    if not os.path.exists(LABEL_PATH):
        print(f"[DATASET] Labels not found at {LABEL_PATH}. Calling download_dataset() ...")
        download_dataset()

    if not os.path.exists(LABEL_PATH):
        raise FileNotFoundError(
            f"Labels file missing: {LABEL_PATH}. Please ensure RSNA dataset is present in {EXTRACTED_DIR}."
        )

    labels_df = pd.read_csv(LABEL_PATH)
    train_ids, val_ids, test_ids = setup_data_splits(labels_df)

    # Instantiate datasets
    train_dataset = PneumoniaDatasetV2(train_ids, labels_df, IMAGE_DIR, IMAGE_SIZE, train=True)
    val_dataset   = PneumoniaDatasetV2(val_ids, labels_df, IMAGE_DIR, IMAGE_SIZE, train=False)
    test_dataset  = PneumoniaDatasetV2(test_ids, labels_df, IMAGE_DIR, IMAGE_SIZE, train=False)

    # Multiprocessing DataLoader with graceful fallback to 0 workers
    try:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn,
            pin_memory=(DEVICE.type == "cuda"),
        )
        # Test worker instantiation
        _ = next(iter(train_loader))
    except Exception as e:
        print(f"[WARN] DataLoader worker initialization failed with {NUM_WORKERS} workers: {e}")
        print("[WARN] Falling back to num_workers=0 for safe single-process execution.")
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn,
            pin_memory=(DEVICE.type == "cuda"),
        )

    # -------------------------------------------------------------------------
    # 2. Pre-Flight Verification Tests (1 to 9)
    # -------------------------------------------------------------------------
    tests_ok = run_preflight_checks(train_dataset, val_dataset, device=DEVICE)
    if not tests_ok:
        print("[FATAL] Pre-flight verification tests failed. Aborting training to protect runtime.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # 3. Test 10: Throughput Benchmark & Dynamic Runtime Budgeting
    # -------------------------------------------------------------------------
    bench_results = run_throughput_benchmark(
        train_loader,
        device=DEVICE,
        warmup_iters=BENCH_WARMUP_ITERS,
        measure_iters=BENCH_MEASURE_ITERS,
        target_epochs=MAX_EPOCHS,
        max_train_size=len(train_dataset),
    )

    planned_train_size = bench_results["final_train_size"]
    planned_epochs     = bench_results["final_epochs"]
    sec_per_img        = bench_results["sec_per_img"]

    # If benchmark recommends subset reduction, update train_dataset and train_loader
    if planned_train_size < len(train_dataset):
        print(f"[RUNTIME SAFETY] Truncating training subset from {len(train_dataset)} to {planned_train_size} images.")
        train_ids = train_ids[:planned_train_size]
        train_dataset = PneumoniaDatasetV2(train_ids, labels_df, IMAGE_DIR, IMAGE_SIZE, train=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=train_loader.num_workers,
            collate_fn=collate_fn,
            pin_memory=(DEVICE.type == "cuda"),
        )

    # -------------------------------------------------------------------------
    # 4. Training Execution
    # -------------------------------------------------------------------------
    training_model = build_model(DEVICE, architecture="improved")
    trained_model, history, best_val_map = train_phase3(
        model=training_model,
        train_loader=train_loader,
        val_dataset=val_dataset,
        device=DEVICE,
        num_epochs=planned_epochs,
        grad_accum_steps=GRAD_ACCUMULATION,
        max_train_budget=TRAIN_BUDGET,
        sec_per_img_est=sec_per_img,
    )

    # -------------------------------------------------------------------------
    # 5. Reload Best Checkpoint into Fresh Model Instance for Evaluation
    # -------------------------------------------------------------------------
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, "best.pth")
    if not os.path.exists(best_ckpt_path):
        best_ckpt_path = os.path.join(CHECKPOINT_DIR, "latest.pth")

    print(f"\n[EVALUATION SETUP] Reloading best checkpoint from {best_ckpt_path} into fresh model instance ...")
    eval_model = build_model(DEVICE, architecture="improved")
    ckpt_data = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    eval_model.load_state_dict(ckpt_data["model_state_dict"])
    eval_model.eval()

    # -------------------------------------------------------------------------
    # 6. Final Test Subset Evaluation
    # -------------------------------------------------------------------------
    print(f"\n[FINAL EVALUATION] Evaluating on fixed test subset ({len(test_dataset)} images) ...")
    test_metrics, _ = evaluate_dataset(
        eval_model, test_dataset, DEVICE, score_threshold=0.001, desc="Test Set Eval"
    )

    # Original paper metrics for comparison
    paper_metrics = {
        "AP@0.4": 0.6849,
        "AP@0.5": 0.4940,
        "AP@0.6": 0.2863,
        "AP@0.7": 0.1040,
        "mAP": 0.3923,
    }

    print("\n" + "=" * 75)
    print("  FINAL EVALUATION RESULTS (SUBSET EVALUATION — 512x512)")
    print("=" * 75)
    print(f"{'Metric':<14} | {'Paper (Original)':<18} | {'Phase 3 Model':<18} | {'Difference':<12}")
    print("-" * 75)
    for t in [0.4, 0.5, 0.6, 0.7]:
        k = f"AP@{t}"
        our_val = test_metrics[k]
        pap_val = paper_metrics[k]
        diff = our_val - pap_val
        print(f"{k:<14} | {pap_val:<18.4f} | {our_val:<18.4f} | {diff:+.4f}")
    diff_map = test_metrics["mAP"] - paper_metrics["mAP"]
    print(f"{'mAP':<14} | {paper_metrics['mAP']:<18.4f} | {test_metrics['mAP']:<18.4f} | {diff_map:+.4f}")
    print("=" * 75)
    print("* Note: Results are subset evaluation metrics evaluated on the fixed 500-image test partition.")

    # Save metrics.json
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "subset_evaluation_notice": "Evaluated on fixed 500-image test subset at 512x512 resolution",
            "test_metrics": test_metrics,
            "paper_baseline": paper_metrics,
            "best_validation_mAP": float(best_val_map),
        }, f, indent=2)
    print(f"[OK] Saved metrics to {metrics_path}")

    # -------------------------------------------------------------------------
    # 7. Post-Training Grad-CAM & Detection Visualizations
    # -------------------------------------------------------------------------
    save_detection_and_gradcam_visualizations(
        eval_model,
        test_dataset,
        device=DEVICE,
        num_visualizations=8,
        score_threshold=0.15,
    )

    # -------------------------------------------------------------------------
    # 8. Final Summary Report
    # -------------------------------------------------------------------------
    total_elapsed = time.time() - overall_start_time
    summary_data = {
        "project": "Pneumonia Detection Using an Improved Algorithm Based on Faster R-CNN",
        "phase": 3,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "total_runtime_seconds": total_elapsed,
        "total_runtime_hours": total_elapsed / 3600.0,
        "completed_epochs": len(history),
        "planned_epochs": planned_epochs,
        "train_subset_size": planned_train_size,
        "validation_subset_size": len(val_dataset),
        "test_subset_size": len(test_dataset),
        "best_validation_mAP": float(best_val_map),
        "test_mAP": float(test_metrics["mAP"]),
        "test_metrics": test_metrics,
        "improvements_implemented": {
            "improvement_1_augmentation": "Affine (rotation [-5,5] deg, translation <=2%), brightness & contrast [0.9,1.1], 4-corner box transformation, negative preservation, no vertical flip",
            "improvement_2_fpn": "Corrected spatial downsampling (C2:128, C3:64, C4:32, C5:16, C6:8), learnable weighted fusion, exact bilinear interpolation, 3x3 smooth convs (P2-P6, 256 ch)",
            "improvement_3_gradcam": "Dedicated post-training Grad-CAM attribution using real pneumonia detection scores hooked at FPN P4",
        },
    }
    summary_path = os.path.join(RESULTS_DIR, "final_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  PHASE 3 EXECUTION COMPLETE IN {total_elapsed/3600:.2f} HOURS")
    print(f"  Summary Report : {summary_path}")
    print(f"  Metrics File   : {metrics_path}")
    print(f"  Checkpoints    : {CHECKPOINT_DIR}")
    print(f"  Visualizations : {RESULTS_DIR}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
