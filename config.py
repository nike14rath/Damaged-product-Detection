# =====================================
# config.py — All experiment parameters
# =====================================

# --- Paths ---
TRAIN_DIR = "dataset/train"
VALID_DIR = "dataset/valid"

# --- Image & Training ---
IMG_SIZE       = 224
BATCH_SIZE     = 16
EPOCHS         = 60

# --- Model ---
BASE_MODEL_WEIGHTS  = "imagenet"
UNFREEZE_LAST_N     = 20        # how many layers from the end to unfreeze

# --- Classification Head ---
DENSE_UNITS    = 256
DROPOUT_RATE   = 0.5

# --- Optimizer ---
LEARNING_RATE  = 1e-4

# --- Callbacks ---
EARLY_STOP_PATIENCE   = 10
REDUCE_LR_FACTOR      = 0.3
REDUCE_LR_PATIENCE    = 4
REDUCE_LR_MIN         = 1e-6
WEIGHT_DECAY          = 1e-4
LEVEL_SMOOTHNING      = 0.1

# --- Augmentation ---
ROTATION_RANGE        = 15
WIDTH_SHIFT           = 0.1
HEIGHT_SHIFT          = 0.1
ZOOM_RANGE            = 0.2
SHEAR_RANGE           = 0.1
HORIZONTAL_FLIP       = True
BRIGHTNESS_RANGE      = [0.8, 1.2]
FILL_MODE             = "nearest"

# --- MLflow ---
MLFLOW_EXPERIMENT_NAME = "MobileNetV2-BinaryClassifier"
RUN_NAME               = "run-03"          # change per experiment
