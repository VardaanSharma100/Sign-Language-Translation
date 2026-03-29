from pathlib import Path

# General
DEVICE = 'cuda'
NUM_WORKERS = 2

# Data paths
BASE_DIR = Path('.')
DATA_DIR = BASE_DIR / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
KEYPOINTS_DIR = PROCESSED_DIR / 'keypoints_npy'
CSV_DIR = PROCESSED_DIR / 'labels'
VOCAB_PATH = DATA_DIR / 'vocab.txt'

# Model paths
WEIGHTS_DIR = BASE_DIR / 'weights'
CHECKPOINT_PATH = WEIGHTS_DIR / 'caption_model.pth'

# Logging
LOG_FILE = BASE_DIR / 'logs' / 'caption_log.txt'
