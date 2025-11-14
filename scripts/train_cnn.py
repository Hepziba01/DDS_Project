import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import sys

# --- Configuration ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'detection_data')
IMG_SIZE = 48  # Small size for CNN speed
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 2  # 0: Drowsy, 1: Alert
SAVE_PATH = os.path.join(PROJECT_ROOT, 'models', 'modified_cnn.h5')


def create_cnn_model(input_shape):
    """Defines the modified, lightweight CNN architecture."""
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        
        # Classifier Head
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    return model

def train_cnn():
    print("Starting Modified CNN Training on CPU/GPU...")
    
    # 1. Data Generators (Loads images from structured folders)
    train_datagen = ImageDataGenerator(
        rescale=1./255, 
        shear_range=0.2, 
        zoom_range=0.2, 
        horizontal_flip=True, 
        validation_split=0.2
    )

    try:
        train_generator = train_datagen.flow_from_directory(
            os.path.join(DATA_DIR, 'train'),
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='rgb',
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training'
        )
        
        validation_generator = train_datagen.flow_from_directory(
            os.path.join(DATA_DIR, 'train'),
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='rgb',
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation'
        )
    except Exception as e:
        print("\n❌ CNN Training failed. Check data structure:")
        print(f"Expected: {DATA_DIR}/train/Alert & {DATA_DIR}/train/Drowsy folders.")
        print(e)
        sys.exit(1)
        
    input_shape = (IMG_SIZE, IMG_SIZE, 3) 
    
    # 2. Build and Compile Model
    model = create_cnn_model(input_shape)
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 3. Train
    model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator
    )

    # 4. Save Model
    model.save(SAVE_PATH)
    print(f"\n✅ Modified CNN trained and saved to {SAVE_PATH}")

if __name__ == '__main__':
    train_cnn()