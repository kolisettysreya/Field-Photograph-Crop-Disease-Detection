from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "tomato" / "colour"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
DEFAULT_CONFIDENCE_THRESHOLD = 0.90
DEFAULT_MARGIN_THRESHOLD = 0.08
MINIMUM_VALIDATION_ACCURACY = 0.85

SUPPORTED_ARCHITECTURES = ("mobilenet_v3_small", "efficientnet_b0")
