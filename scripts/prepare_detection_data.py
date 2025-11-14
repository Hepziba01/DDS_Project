import cv2
import os
import numpy as np
import glob
import shutil
import sys

# --- Configuration (Adjust the number of subsets (e.g., train/val/test) as needed) ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')

# Source folders from your current structure
SOURCE_DIRS = {
    'Alert': os.path.join(DATA_ROOT, 'detection_data', 'train','images', 'Alert'),
    'Drowsy': os.path.join(DATA_ROOT, 'detection_data', 'train','images','Drowsy')
}

# Target YOLO parallel folders
TARGET_IMAGE_DIR = os.path.join(DATA_ROOT, 'detection_data', 'train', 'images')
TARGET_LABEL_DIR = os.path.join(DATA_ROOT, 'detection_data', 'train', 'labels')
CASCADE_PATH = os.path.join(DATA_ROOT, 'cascades', 'haarcascade_frontalface_default.xml')

FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)
FACE_CLASS_ID = 0 # Class ID 0 for 'face'

def convert_bbox_to_yolo(x, y, w, h, img_w, img_h):
    """Converts pixel bounding box (x, y, w, h) to normalized YOLO format (xc, yc, w, h)."""
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    width = w / img_w
    height = h / img_h
    return f"{FACE_CLASS_ID} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"

def prepare_detection_data():
    """Consolidates images, ensures structure, and generates YOLO annotations."""
    
    if not os.path.exists(CASCADE_PATH) or FACE_CASCADE.empty():
        print("FATAL ERROR: Haar Cascade not loaded. Cannot proceed with auto-labeling.")
        sys.exit(1)

    # 1. Create/Clear Target Directories (important for moving files)
    os.makedirs(TARGET_IMAGE_DIR, exist_ok=True)
    os.makedirs(TARGET_LABEL_DIR, exist_ok=True)
    
    # Optionally delete existing files in target dirs if rerunning
    # for f in os.listdir(TARGET_IMAGE_DIR): os.remove(os.path.join(TARGET_IMAGE_DIR, f))
    # for f in os.listdir(TARGET_LABEL_DIR): os.remove(os.path.join(TARGET_LABEL_DIR, f))


    total_files = 0
    faces_annotated = 0

    # 2. Consolidate Images and Annotate
    print("\n--- Starting Data Consolidation and Auto-Labeling ---")
    for original_class, src_dir in SOURCE_DIRS.items():
        if not os.path.isdir(src_dir):
             print(f"Skipping: Source directory not found: {src_dir}")
             continue
             
        image_files = glob.glob(os.path.join(src_dir, '*.*')) # Look for any file extension
        
        for img_path in image_files:
            total_files += 1
            filename = os.path.basename(img_path)
            new_img_path = os.path.join(TARGET_IMAGE_DIR, filename)
            label_path = os.path.join(TARGET_LABEL_DIR, os.path.splitext(filename)[0] + '.txt')

            # Move the image to the shared folder
            shutil.copy(img_path, new_img_path) # Use copy instead of move to preserve original folder structure for CNN training
            
            # --- Auto-Labeling Logic ---
            img = cv2.imread(new_img_path)
            if img is None:
                print(f"Skipping corrupt image: {img_path}")
                continue

            h, w, _ = img.shape
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                yolo_line = convert_bbox_to_yolo(x, y, fw, fh, w, h)
                
                with open(label_path, 'w') as f:
                    f.write(yolo_line + '\n')
                faces_annotated += 1
            else:
                # Create an empty label file if no face is detected
                open(label_path, 'w').close() 

    print(f"\n--- Process Complete ---")
    print(f"Total Images Consolidated: {total_files}")
    print(f"Successfully Annotated Faces: {faces_annotated}")
    print(f"Annotation accuracy depends entirely on Haar Cascade quality.")

if __name__ == '__main__':
    prepare_detection_data()