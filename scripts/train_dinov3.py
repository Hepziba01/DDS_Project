import torch
import torch.nn as nn
from transformers import AutoModel, AutoImageProcessor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
import sys
import numpy as np

# --- Configuration ---
NUM_CLASSES = 3 # Alert, Drowsy, Yawning
DINOV3_CHECKPOINT = "facebook/dinov3-vitb16-pretrain-lvd1689m"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_PATH = os.path.join(PROJECT_ROOT, 'models', 'dinov3_backbone.pth')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 5

# --- Custom Dataset Placeholder (MUST BE REPLACED) ---
# This class needs to load images and classify them into 3 categories (Alert/Drowsy/Yawn).
class DrowsinessClassificationDataset(Dataset):
    def __init__(self, data_dir):
        # NOTE: This must be replaced with code to load your actual image files and labels (0, 1, 2)
        print("WARNING: Using Simulated Dataset. Replace DrowsinessClassificationDataset with actual data loading logic.")
        self.size = 1000 # Simulated number of images

    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        # SIMULATED: 3-channel, 224x224 tensor input, and a random label
        return torch.randn(3, 224, 224), torch.randint(0, NUM_CLASSES, (1,)).squeeze(0)


class DINOv3Classifier(nn.Module):
    """Linear classification head on top of a frozen DINOv3 backbone."""
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        feature_dim = 768 # ViT-B/16 output size
        
        # Linear classification layers
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        # Use the global feature vector (CLS token, index 0 of the hidden state)
        pooled_features = outputs.last_hidden_state[:, 0, :]
        return self.classifier(pooled_features)

def fine_tune_dinov3():
    print(f"Starting DINOv3 Feature Fine-Tuning on device: {device}")
    
    try:
        # 1. Load Pretrained Backbone and Processor
        backbone = AutoModel.from_pretrained(DINOV3_CHECKPOINT).to(device)
        # processor = AutoImageProcessor.from_pretrained(DINOV3_CHECKPOINT)
        
        # 2. Freeze Backbone
        for param in backbone.parameters():
            param.requires_grad = False

        # 3. Initialize Classifier Head and Data
        model = DINOv3Classifier(backbone, num_classes=NUM_CLASSES).to(device)
        
        # Placeholder for data loading
        dataset = DrowsinessClassificationDataset(os.path.join(PROJECT_ROOT, 'data'))
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        
        # --- TRAINING LOOP ---
        model.train()
        for epoch in range(EPOCHS): 
            for batch_idx, (inputs, labels) in enumerate(dataloader):
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                if batch_idx % 10 == 0:
                     print(f"Epoch {epoch+1}/{EPOCHS}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")
        
        print("\nDINOv3 Fine-Tuning Complete.")
        
        # 4. Save Final Model Weights (State Dict)
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"✅ DINOv3 Classifier saved to: {SAVE_PATH}")

    except Exception as e:
        print(f"\n❌ DINOv3 Training Failed: {e}")
        print("Tip: Check network connectivity for downloading HuggingFace weights and verify PyTorch/CUDA setup.")
        sys.exit(1)

if __name__ == '__main__':
    fine_tune_dinov3()