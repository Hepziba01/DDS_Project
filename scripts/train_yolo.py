# train_yolo.py
import torch
from ultralytics import YOLO
import os
import sys

# --- Configuration ---

# Define the root of your project
# Assumes this script is run from the main project folder (C:\DDS_Project)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)) 

# Path to your NEW YAML configuration file (the one for 2 classes)
# Make sure this file exists and the paths inside it are correct!
DATA_CONFIG_PATH = os.path.join(PROJECT_ROOT, 'data', 'drowsiness_yolo.yaml')

# Path where the final trained model will be saved
SAVE_MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
SAVE_MODEL_PATH = os.path.join(SAVE_MODEL_DIR, 'yolo_v26_auto.pt')

# --- Main Training Function ---
def train_yolo():
    # 1. Create models directory if it doesn't exist
    os.makedirs(SAVE_MODEL_DIR, exist_ok=True)

    # 2. Check if YAML file exists
    if not os.path.exists(DATA_CONFIG_PATH):
        print(f"❌ FATAL ERROR: Cannot find dataset config file at: {DATA_CONFIG_PATH}")
        print("Please ensure the file exists and the path is correct.")
        sys.exit(1) # Exit the script if config is missing

    # 3. Load Pretrained Model
    # You can choose different sizes like 'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt'
    model = YOLO('yolov8m.pt') 

    # 4. Determine Device (GPU or CPU)
    # Check if CUDA (NVIDIA GPU) is available
    if torch.cuda.is_available():
        device = 'cuda' # or specify GPU index like 0, 1 etc. e.g. device=0
        print("✅ GPU detected. Training will run on GPU.")
    else:
        device = 'cpu'
        print("⚠️ No GPU detected. Training will run on CPU (might be slow).")
        print("   Consider installing PyTorch with CUDA support if you have an NVIDIA GPU.")

    # 5. Start Training
    print(f"--- Starting YOLO Training using {DATA_CONFIG_PATH} ---")
    try:
        results = model.train(
            data=DATA_CONFIG_PATH,      # Path to your YAML file
            epochs=20,                  # Number of training rounds (start with 50, increase later if needed)
            batch=8,                   # Images per batch (reduce if you run out of GPU memory, e.g., 8 or 4)
            imgsz=640,                  # Image size for training
            device=device,              # Use 'cuda' or 'cpu'
            project=os.path.join(PROJECT_ROOT, 'runs'), # Where to save training logs/results
            name='yolo_auto_run',       # Subfolder name for this specific run
            exist_ok=True,              # Allows overwriting previous runs with the same name
            workers=0                   # Set to 0 for better stability on Windows
            # Add other hyperparameters here if needed (e.g., learning rate: lr0=0.01)
        )
        print("\n--- YOLO Training Finished ---")

    except Exception as e:
        print(f"\n❌ FATAL ERROR during YOLO Training:")
        print(e)
        sys.exit(1) # Exit script on error

    # 6. Save Final Weights
    # Ultralytics automatically saves the best model during training.
    # We find it and move/rename it to our desired location.
    try:
        run_dir = os.path.join(PROJECT_ROOT, 'runs', 'yolo_auto_run')
        best_weight_path = os.path.join(run_dir, 'weights', 'best.pt')

        if os.path.exists(best_weight_path):
            # Move and rename the best model weights
            os.replace(best_weight_path, SAVE_MODEL_PATH)
            print(f"\n✅ Best YOLO Model saved to: {SAVE_MODEL_PATH}")
        else:
            print(f"\n❌ YOLO Training completed, but 'best.pt' was not found in {run_dir}/weights.")
            print("   Check the training logs above for potential issues.")

    except Exception as e:
        print(f"\n❌ Error saving/moving the final model:")
        print(e)


# --- Run the Script ---
if __name__ == '__main__':
    train_yolo()