"""Central configuration for the weather classification project.

Only edit this file for most competition-site changes: paths, class count,
model choice, training hyperparameters, and optional optimizations.
"""

from pathlib import Path


# Project paths. They are relative to this file, not hard-coded to one machine.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_DIR = BASE_DIR / "logs"

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"
CLASS_TO_IDX_PATH = CHECKPOINT_DIR / "class_to_idx.json"
TRAIN_LOG_PATH = LOG_DIR / "train_log.txt"
EVALUATE_RESULT_PATH = OUTPUT_DIR / "evaluate_result.txt"
SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"
INFER_SPEED_PATH = OUTPUT_DIR / "infer_speed.txt"


# Data and model settings.
IMAGE_SIZE = 224
NUM_CLASSES = 2
AUTO_DETECT_NUM_CLASSES = True

# Supported: mobilenet_v3_large, mobilenet_v3_small, efficientnet_b0, resnet18
MODEL_NAME = "mobilenet_v3_large"
USE_PRETRAINED = True


# Training settings.
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 3e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True
SEED = 42


# Optimization switches.
USE_AMP = True
LABEL_SMOOTHING = 0.05
USE_WEIGHTED_LOSS = False
EARLY_STOPPING_PATIENCE = 7

# Freeze the first N backbone blocks. Use 0 for full fine-tuning.
FREEZE_BACKBONE_LAYERS = 0


# Prediction and speed-test settings.
INFER_BATCH_SIZE = 64
USE_TTA = False
PREDICT_LABEL_MODE = "class_name"  # class_name or index
SPEED_TEST_BATCH_SIZE = 32
SPEED_TEST_ITERS = 100
SPEED_TEST_WARMUP = 10


# Normalization values from ImageNet. They work well with pretrained backbones.
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


def ensure_directories() -> None:
    """Create project folders used by scripts if they do not exist."""
    for directory in [
        DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        CHECKPOINT_DIR,
        OUTPUT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
