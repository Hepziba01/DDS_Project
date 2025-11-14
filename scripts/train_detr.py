import torch
from ultralytics import RTDETR
import os
import sys

# --- Configuration ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CONFIG_PATH = os.path.join(PROJECT_ROOT, 'data', 'drowsiness_yolo.yaml')
SAVE_MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 're_detr.pt')

def train_detr():
    # 1. Load RT-DETR-L model (often the best balance of speed and accuracy for DETR)
    model = RTDETR('rtdetr-l.yaml') 

    # 2. Start Training
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Starting Re DETR Training on device: {device}")
    
    try:
        results = model.train(
            data=DATA_CONFIG_PATH,
            imgsz=640,
            epochs=30, 
            batch=8,
            device=device,
            project='runs',
            name='detr_dds_run'
        )
    except Exception as e:
        print(f"DETR Training failed. Ensure COCO data formatting is correct.")
        print(e)
        sys.exit(1)
    
    # 3. Save Final Weights
    run_dir = os.path.join(PROJECT_ROOT, 'runs', 'detect', 'detr_dds_run')
    best_weight_path = os.path.join(run_dir, 'weights', 'best.pt')
    
    if os.path.exists(best_weight_path):
        os.makedirs(os.path.dirname(SAVE_MODEL_PATH), exist_ok=True)
        os.replace(best_weight_path, SAVE_MODEL_PATH)
        print(f"\n✅ DETR Model saved to: {SAVE_MODEL_PATH}")
    else:
        print("\n❌ DETR Training did not produce a final model weight file.")

if __name__ == '__main__':
    train_detr()