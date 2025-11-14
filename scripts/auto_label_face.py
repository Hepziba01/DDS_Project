# auto_label_face.py
import mediapipe as mp
import cv2
import numpy as np
import os
import glob

print("Starting Mediapipe Auto-Labeler...")

# --- 1. Configuration (EDIT THESE) ---
# !! Point this to the folder containing your images !!
# Example using relative paths (assumes script is run from DDS_Project folder):
IMAGE_DIR = r"data\detection_data\train\images" 

# !! This is where the new .txt label files will be saved !!
LABEL_DIR = r"data\detection_data\train\labels_1" 
# ------------------------------------

# Create the output directory if it doesn't exist
os.makedirs(LABEL_DIR, exist_ok=True)

# Initialize Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,       # Process static images
    max_num_faces=1,              # Assume one face per image
    refine_landmarks=True,        # Get detailed eye landmarks
    min_detection_confidence=0.5
)

# --- 2. Landmark Indices for Eyes ---
# These specific indices are used for EAR calculation and bounding box
LEFT_EYE_IDXS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_IDXS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# --- 3. Helper Functions ---
def get_bounding_box(landmarks, landmark_idxs, img_shape):
    """Calculates the YOLO bounding box from a list of landmarks."""
    if not landmarks: # Check if landmarks list is empty or None
        return None 

    valid_indices = [idx for idx in landmark_idxs if 0 <= idx < len(landmarks)]
    if not valid_indices: # Check if there are any valid indices left
        print(f"Warning: No valid landmark indices found in range for this eye.")
        return None

    x_coords = [landmarks[i].x for i in valid_indices]
    y_coords = [landmarks[i].y for i in valid_indices]
    
    if not x_coords or not y_coords: # Check if coordinates were actually extracted
        print(f"Warning: Could not extract coordinates for indices: {valid_indices}")
        return None

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    # Convert to YOLO format (normalized center_x, center_y, width, height)
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    # Basic check for valid box dimensions
    if width <= 0 or height <= 0:
         print(f"Warning: Invalid bounding box dimensions calculated ({width}x{height}).")
         return None

    return center_x, center_y, width, height

def get_eye_aspect_ratio(landmarks, landmark_idxs):
    """Calculates the Eye Aspect Ratio (EAR) to check if an eye is closed."""
    if not landmarks:
         return 0.0 # Return a default/neutral value

    # Ensure all required indices are within the bounds of the landmarks list
    # These indices correspond to P1..P6 in the standard EAR calculation
    required_indices = [landmark_idxs[0], landmark_idxs[3], landmark_idxs[5], 
                        landmark_idxs[8], landmark_idxs[11], landmark_idxs[13]]
    if any(idx >= len(landmarks) or idx < 0 for idx in required_indices):
         print(f"Warning: One or more EAR indices out of bounds (max index: {len(landmarks)-1}). Indices needed: {required_indices}")
         return 0.0 # Indicate an issue calculating EAR

    # Get the specific landmark points needed for EAR (P1 to P6)
    p1 = landmarks[landmark_idxs[0]]  # Horizontal point 1
    p4 = landmarks[landmark_idxs[8]]  # Horizontal point 2
    p2 = landmarks[landmark_idxs[3]]  # Vertical point 1 upper
    p6 = landmarks[landmark_idxs[13]] # Vertical point 1 lower 
    p3 = landmarks[landmark_idxs[5]]  # Vertical point 2 upper
    p5 = landmarks[landmark_idxs[11]] # Vertical point 2 lower

    # Calculate vertical distances (absolute difference in y-coordinates)
    ver_dist1 = abs(p2.y - p6.y)
    ver_dist2 = abs(p3.y - p5.y)
    
    # Calculate horizontal distance (absolute difference in x-coordinates)
    hor_dist = abs(p1.x - p4.x)
    
    # Calculate EAR
    ear = (ver_dist1 + ver_dist2) / (2.0 * hor_dist + 1e-6) # Add epsilon to prevent division by zero
    return ear

# --- 4. Main Processing Loop ---
# Find all common image file types
image_files = glob.glob(os.path.join(IMAGE_DIR, '*.jpg')) + \
              glob.glob(os.path.join(IMAGE_DIR, '*.png')) + \
              glob.glob(os.path.join(IMAGE_DIR, '*.jpeg'))

print(f"Found {len(image_files)} images in '{IMAGE_DIR}'. Starting processing...")
files_processed = 0
files_failed = 0

for img_path in image_files:
    filename_no_ext = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(LABEL_DIR, f"{filename_no_ext}.txt")
    
    # Read the image using OpenCV
    image = cv2.imread(img_path)
    if image is None:
        print(f"Warning: Could not read image {img_path}. Skipping.")
        files_failed += 1
        continue
    
    # Process the image with Mediapipe Face Mesh
    # Convert BGR (OpenCV default) to RGB (Mediapipe expects)
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    yolo_labels = [] # List to hold labels for this image (left eye, right eye)
    if results.multi_face_landmarks:
        # Assuming only one face per image as configured
        face_landmarks = results.multi_face_landmarks[0].landmark
        
        # --- Process Left Eye ---
        left_ear = get_eye_aspect_ratio(face_landmarks, LEFT_EYE_IDXS)
        left_bbox = get_bounding_box(face_landmarks, LEFT_EYE_IDXS, image.shape)
        
        # Check if bounding box calculation was successful
        if left_bbox:
            # Class 0: eyes_opened, Class 1: eyes_closed
            # You might need to adjust this EAR threshold based on your images
            left_class_id = 0 if left_ear > 0.2 else 1 
            yolo_labels.append(f"{left_class_id} {left_bbox[0]:.6f} {left_bbox[1]:.6f} {left_bbox[2]:.6f} {left_bbox[3]:.6f}")
        else:
             print(f"Warning: Could not generate left eye bounding box for {os.path.basename(img_path)}.")

        # --- Process Right Eye ---
        right_ear = get_eye_aspect_ratio(face_landmarks, RIGHT_EYE_IDXS)
        right_bbox = get_bounding_box(face_landmarks, RIGHT_EYE_IDXS, image.shape)

        # Check if bounding box calculation was successful
        if right_bbox:
            # Class 0: eyes_opened, Class 1: eyes_closed
            right_class_id = 0 if right_ear > 0.2 else 1 # Same threshold
            yolo_labels.append(f"{right_class_id} {right_bbox[0]:.6f} {right_bbox[1]:.6f} {right_bbox[2]:.6f} {right_bbox[3]:.6f}")
        else:
             print(f"Warning: Could not generate right eye bounding box for {os.path.basename(img_path)}.")
        
        # --- Save the .txt file only if at least one valid label was generated ---
        if yolo_labels:
            try:
                with open(label_path, 'w') as f:
                    f.write("\n".join(yolo_labels))
                files_processed += 1
            except Exception as e:
                print(f"Error writing label file {label_path}: {e}")
                files_failed += 1
        else:
            print(f"Warning: No valid eye bounding boxes generated for {os.path.basename(img_path)}. No label file created.")
            # Decide if this counts as a failure or just an image with no detectable eyes
            files_failed +=1 
            
    else:
        print(f"Warning: No face detected in {os.path.basename(img_path)}. No label created.")
        files_failed += 1

# --- 5. Final Summary ---
print(f"\n✅ Auto-labeling finished for directory: {IMAGE_DIR}")
print(f"Files processed successfully (labels created): {files_processed}")
print(f"Files failed (no face or failed box calculation): {files_failed}")
print(f"New labels were saved in: {LABEL_DIR}")

# Clean up Mediapipe resources
face_mesh.close()