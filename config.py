from pathlib import Path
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
for p in (RAW_DIR, ROI_DIR, REVIEW_DIR, ROI_QC_DIR, GRADCAM_DIR, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)
