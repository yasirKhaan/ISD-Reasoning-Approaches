import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration
class Config:
    DATA_DIR = 'processed_dataset'
    BATCH_SIZE = 32
    NUM_EPOCHS = 1
    LEARNING_RATE = 0.001
    IMG_SIZE = 224
    NUM_WORKERS = 0  # Set to 0 for macOS to avoid multiprocessing issues
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_SAVE_PATH = 'best_mura_model.pth'
    CHECKPOINT_PATH = 'checkpoint_mura_model.pth'

config = Config()

# Custom Dataset Class
class MURADataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with body part folders (e.g., train/ or valid/)
            transform (callable, optional): Optional transform to be applied on a sample
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        
        # Load all images and labels
        for body_part in os.listdir(root_dir):
            body_part_path = os.path.join(root_dir, body_part)
            if not os.path.isdir(body_part_path):
                continue
            
            print(f"Processing {body_part}...")
            
            # Iterate through all image files in body part folder
            for img_name in os.listdir(body_part_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(body_part_path, img_name)
                    
                    # Determine label from filename (positive=1 means abnormal, negative=0 means normal)
                    label = 1 if 'positive' in img_name.lower() else 0
                    
                    self.samples.append(img_path)
                    self.labels.append(label)
        
        print(f"Loaded {len(self.samples)} images")
        print(f"Normal (negative): {self.labels.count(0)}, Abnormal (positive): {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Data Transforms
train_transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

# Main execution block
if __name__ == '__main__':
    # Load Datasets
    print("Loading training data...")
    train_dataset = MURADataset(
        root_dir=os.path.join(config.DATA_DIR, 'train'),
        transform=train_transform
    )

    print("\nLoading validation data...")
    val_dataset = MURADataset(
        root_dir=os.path.join(config.DATA_DIR, 'valid'),
        transform=val_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=config.NUM_WORKERS,
        pin_memory=False  # Disabled for compatibility with MPS/CPU
    )

    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=config.NUM_WORKERS,
        pin_memory=False  # Disabled for compatibility with MPS/CPU
    )

    # Model Architecture - Using ResNet34 with transfer learning
    class MURACNNModel(nn.Module):
        def __init__(self, pretrained=True):
            super(MURACNNModel, self).__init__()
            
            # Load pretrained ResNet34
            self.backbone = models.resnet34(pretrained=pretrained)
            
            # Modify the final fully connected layer
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 1),
                nn.Sigmoid()
            )
        
        def forward(self, x):
            return self.backbone(x)

    # Initialize model
    model = MURACNNModel(pretrained=True).to(config.DEVICE)
    print(f"\nModel initialized on {config.DEVICE}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss function and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # Training function
    def train_epoch(model, dataloader, criterion, optimizer, device):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc='Training')
        for images, labels in pbar:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({'loss': running_loss / (pbar.n + 1), 
                                'acc': 100 * correct / total})
        
                epoch_loss = running_loss / len(dataloader)
                epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc

    # Validation function
    def validate_epoch(model, dataloader, criterion, device):
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_labels = []
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
                pbar = tqdm(dataloader, desc='Validation')
                for images, labels in pbar:
                        images = images.to(device)
                        labels = labels.float().unsqueeze(1).to(device)
                        
                        # Forward pass
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                        
                        # Statistics
                        running_loss += loss.item()
                        predicted = (outputs > 0.5).float()
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                        
                        # Store for metrics
                        all_labels.extend(labels.cpu().numpy())
                        all_predictions.extend(predicted.cpu().numpy())
                        all_probabilities.extend(outputs.cpu().numpy())
                        
                        pbar.set_postfix({'loss': running_loss / (pbar.n + 1), 
                                        'acc': 100 * correct / total})
                
                        epoch_loss = running_loss / len(dataloader)
                        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc, all_labels, all_predictions, all_probabilities

    # Training loop
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_loss = float('inf')

    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE
        )
        
        # Validate
        val_loss, val_acc, _, _, _ = validate_epoch(
            model, val_loader, criterion, config.DEVICE
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Store metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, config.MODEL_SAVE_PATH)
            print(f"✓ Best model saved with val_loss: {val_loss:.4f}")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
        }, config.CHECKPOINT_PATH)

    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)

    # Load best model for evaluation
    print("\nLoading best model for evaluation...")
    checkpoint = torch.load(config.MODEL_SAVE_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Final Evaluation
    print("\n" + "="*50)
    print("Final Evaluation on Validation Set")
    print("="*50)

    val_loss, val_acc, y_true, y_pred, y_prob = validate_epoch(
        model, val_loader, criterion, config.DEVICE
    )

    # Convert to numpy arrays
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    y_prob = np.array(y_prob).flatten()

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Abnormal']))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix saved as 'confusion_matrix.png'")

    # ROC Curve and AUC
    auc_score = roc_auc_score(y_true, y_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ ROC curve saved as 'roc_curve.png'")
    print(f"AUC Score: {auc_score:.4f}")

    # Training History Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss plot
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(val_accs, label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Training history saved as 'training_history.png'")

    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'train_acc': train_accs,
        'val_loss': val_losses,
        'val_acc': val_accs
    })
    metrics_df.to_csv('training_metrics.csv', index=False)
    print("✓ Training metrics saved as 'training_metrics.csv'")

    print("\n" + "="*50)
    print("All outputs saved successfully!")
    print(f"Best model: {config.MODEL_SAVE_PATH}")
    print(f"Final Validation Accuracy: {val_acc:.2f}%")
    print(f"AUC Score: {auc_score:.4f}")
    print("="*50)