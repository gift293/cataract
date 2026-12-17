from datetime import datetime
from pathlib import Path

# 全项目统一约定：CSV 一律写为 UTF-8 无 BOM；读取时兼容旧版带 BOM 文件。
CSV_ENCODING = 'utf-8'
LEGACY_CSV_ENCODING = 'utf-8-sig'
# 患者编号统一为零填充三位，例如 P006；文件名沿用 P006_OD_G1.jpg 形式。
PATIENT_ID_PREFIX = 'P'
PATIENT_ID_WIDTH = 3
# 每次运行的目录统一为 outputs/<流程>/<时间戳>，时间戳精确到微秒避免冲突。
RUN_DIR_FORMAT = '%Y%m%d_%H%M%S_%f'
DEMO_FLOW = 'demo'
DEMO_V3_FLOW = 'demo_v3'

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
ROI_DIR = DATA_DIR / 'roi'
REVIEW_DIR = DATA_DIR / 'review'
ROI_BOXES_FILE = DATA_DIR / 'roi_boxes.csv'
LABELS_FILE = DATA_DIR / 'labels.csv'
SPLIT_FILE = DATA_DIR / 'patient_split.csv'
ROI_MANIFEST = DATA_DIR / 'roi_manifest.csv'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
ROI_QC_DIR = OUTPUTS_DIR / 'roi_qc'
GRADCAM_DIR = OUTPUTS_DIR / 'gradcam'
MODEL_DIR = PROJECT_ROOT / 'models'
ROI_DETECTOR_MODEL = MODEL_DIR / 'roi_detector.pth'
BEST_MODEL = MODEL_DIR / 'best_model.pth'
OUTPUT_SIZE = 300
ROI_MARGIN = 1.10
ROI_CONFIDENCE_THRESHOLD = 0.70
IMAGE_EXTENSIONS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
CLASS_NAMES = ['Normal','Mild','Moderate','Severe']
SEED = 42
SAVE_ROI_QC = SAVE_QC = True
GRADCAM_INPUT_DIR = ROI_DIR
GRADCAM_OUTPUT_DIR = GRADCAM_DIR
def make_run_dir(flow):
    """Create and return a standardized run directory for the given flow."""
    path = OUTPUTS_DIR / flow / datetime.now().strftime(RUN_DIR_FORMAT)
    path.mkdir(parents=True, exist_ok=True)
    return path


for p in (RAW_DIR, ROI_DIR, REVIEW_DIR, ROI_QC_DIR, GRADCAM_DIR, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)
