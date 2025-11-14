

auto_label_face.py (Mediapipe Auto-Labeler)
Purpose
This script automatically generates object detection labels in YOLO .txt format. It reads images from a specified directory, uses Mediapipe Face Mesh to detect facial landmarks, calculates the Eye Aspect Ratio (EAR) for each eye, classifies the eye as eyes_opened (Class 0) or eyes_closed (Class 1), and saves a .txt file with the class ID and bounding box coordinates for each eye.

Dependencies
mediapipe

opencv-python

numpy

Install with: pip install mediapipe opencv-python numpy

Configuration
Before running, you must edit the following variables inside the script:

IMAGE_DIR: Set this to the path of your input image folder (e.g., r"data\detection_data\train\images").

LABEL_DIR: Set this to the path of your output label folder (e.g., r"data\detection_data\train\labels").

How to Run
Ensure your venv is active.

Navigate to the root project directory (DDS_Project).

Run the script (assuming it's in a scripts folder):

Bash

python scripts/auto_label_face.py
Repeat the process for your validation images by changing the IMAGE_DIR and LABEL_DIR paths accordingly.







train_yolo.py (YOLOv8 Training)
Purpose
This script trains the YOLOv8m (medium) object detection model on the custom eye-state dataset. It uses the drowsiness_eyes_2class.yaml file to find the data and class information.

Dependencies
ultralytics

torch

Install with: pip install ultralytics

Configuration
drowsiness_eyes_2class.yaml: This file must be created in the data directory. It needs to contain the absolute paths to your train and val image folders, nc: 2, and names: ['eyes_opened', 'eyes_closed'].

Script Paths: Verify DATA_CONFIG_PATH and SAVE_MODEL_PATH in the script are correct for your project structure.

Hyperparameters: You can adjust epochs, batch, imgsz, etc., inside the model.train() call.

How to Run
Ensure your venv is active and you have a CUDA-enabled GPU (recommended).

Navigate to the root project directory (DDS_Project).

Run the script:

Bash

python scripts/train_yolo.py
The final best.pt model will be saved as models/yolo_v26_2class.pt.






train_detr.py (RT-DETR Training)
Purpose
This script trains the RT-DETR-L (Large) object detection model on the custom eye-state dataset. This is the optimized training script, using AdamW and 200 epochs with early stopping.

Dependencies
ultralytics

torch

Install with: pip install ultralytics

Configuration
drowsiness_eyes_2class.yaml: This script uses the same YAML file as train_yolo.py.

Hyperparameters: Key parameters (NUM_EPOCHS, OPTIMIZER_TYPE, INITIAL_LR, BATCH_SIZE, PATIENCE_EPOCHS) are at the top of the script for easy modification.

How to Run
Ensure your venv is active and you have a CUDA-enabled GPU.

Navigate to the root project directory (DDS_Project).

Run the script:

Bash

python scripts/train_detr.py
The final best.pt model will be saved as models/re_detr_auto.pt.








train_dino.py (DINOv3 Classifier Training)
Purpose
This script trains a classifier head on top of a frozen DINOv3-ViT backbone. It uses the image-level classification dataset (folders named 0_alert, 1_drowsy).

Dependencies
torch

torchvision

transformers

huggingface_hub

Install with: pip install torch torchvision transformers huggingface_hub

Configuration
Hugging Face Token: You must replace "YOUR_HF_TOKEN_HERE" at the top of the script with your valid Hugging Face Read token.

Dataset Path: Ensure DINO_DATA_PATH points to your classification train folder (which contains the 0_alert and 1_drowsy subfolders).

Hyperparameters: BATCH_SIZE and EPOCHS can be adjusted at the top of the script.

How to Run
Ensure your venv is active and you have a CUDA-enabled GPU.

Navigate to the root project directory (DDS_Project).

Run the script:

Bash

python scripts/train_dino.py
The final trained classifier head (state dictionary) will be saved as models/dinov3_classifier.pth.





evaluate_detectors.py
Purpose
This script runs the validation/evaluation process for the trained object detection models (YOLO and RT-DETR) on the dataset's val or test split. It prints the official mAP, Precision, and Recall metrics to the console.

Dependencies
ultralytics

Configuration
drowsiness_eyes_2class.yaml: Must be configured with the correct paths to your data.

Model Paths: Ensure YOLO_MODEL_PATH and DETR_MODEL_PATH point to your trained .pt files.

EVAL_SPLIT: Change this variable from 'val' to 'test' if you have a separate test set defined in your YAML.

How to Run
Ensure your venv is active.

Navigate to the root project directory (DDS_Project).

Run the script:

Bash

python scripts/evaluate_detectors.py







evaluate_classifiers.py
Purpose
This script evaluates the performance (Accuracy, Precision, Recall, F1-Score, Confusion Matrix) of the two image classification models (DINOv3 and CNN) on the test split of the classification dataset.

Dependencies
torch

torchvision

transformers

huggingface_hub

tensorflow

scikit-learn

numpy

Install with: pip install torch torchvision transformers huggingface_hub tensorflow scikit-learn numpy

Configuration
Hugging Face Token: You must replace "YOUR_HF_TOKEN_HERE" at the top.

Model Paths: Ensure DINO_MODEL_PATH and CNN_MODEL_PATH point to your trained .pth and .h5 files.

TEST_DATA_PATH: Ensure this points to your classification test folder (which contains 0_alert and 1_drowsy subfolders).

CNN Input Shape: The script assumes the CNN (model.summary()) requires 48x48 images. If your modified_cnn.h5 was trained on a different size, you must change the img_height, img_width variables in the Keras evaluation section.

How to Run
Ensure your venv is active.

Navigate to the root project directory (DDS_Project).

Run the script:

Bash

python scripts/evaluate_classifiers.py








rtapp.py (Streamlit Application)
Purpose
This is the main executable file that runs the interactive web application. It loads all four trained models, provides a UI for model selection, captures webcam images, performs real-time inference, and sends automated alerts to an N8n webhook.

Dependencies
streamlit

ultralytics

torch

torchvision

transformers

tensorflow

scikit-learn

numpy

opencv-python

requests

matplotlib

seaborn

pandas

Pillow

huggingface_hub

Install with: pip install streamlit ultralytics torch torchvision transformers tensorflow scikit-learn numpy opencv-python requests matplotlib seaborn pandas Pillow huggingface_hub

Configuration
Model Paths: Ensure the paths in the MODEL_PATHS dictionary at the top of the script point to your four trained models.

Hugging Face Token: You must replace "YOUR_HF_TOKEN_HERE" at the top.

get_simulated_metrics_data(): Replace the simulated data in this function with your actual evaluation metrics from the evaluate_*.py scripts to show real data in the "Performance Metrics" tab.

How to Run
Ensure your venv is active.

Navigate to the root project directory (DDS_Project).

Run the app using the streamlit run command:

Bash

streamlit run rtapp.py
Streamlit will open the application in your default web browser.