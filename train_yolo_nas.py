"""
YOLO-NAS Training Script
Trains YOLO-NAS model on custom box detection dataset
"""

import os
import torch
import numpy as np

# Fix for PyTorch 2.8.0 compatibility with super-gradients
# This allows loading of numpy objects in checkpoints
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar
])

from super_gradients.training import Trainer
from super_gradients.training import dataloaders
from super_gradients.training.dataloaders.dataloaders import coco_detection_yolo_format_train, coco_detection_yolo_format_val
from super_gradients.training import models
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics_050
from super_gradients.training.models.detection_models.pp_yolo_e import PPYoloEPostPredictionCallback

# Dataset configuration
DATASET_ROOT = 'data/data_clean_yolo'
TRAIN_IMAGES_DIR = os.path.join(DATASET_ROOT, 'train/images')
TRAIN_LABELS_DIR = os.path.join(DATASET_ROOT, 'train/labels')
VAL_IMAGES_DIR = os.path.join(DATASET_ROOT, 'val/images')
VAL_LABELS_DIR = os.path.join(DATASET_ROOT, 'val/labels')

# Class names
CLASSES = ['box_low', 'box_med', 'box_high']
NUM_CLASSES = len(CLASSES)

# Training hyperparameters
EPOCHS = 20  # Adjust based on your needs
BATCH_SIZE = 8  # Adjust based on your GPU/CPU memory
INPUT_SIZE = 640  # Standard YOLO size
CHECKPOINT_DIR = 'checkpoints'
EXPERIMENT_NAME = 'yolo_nas_box_detection'

def setup_dataloaders():
    """Set up training and validation dataloaders"""
    
    # Training dataloader with augmentations
    train_data = coco_detection_yolo_format_train(
        dataset_params={
            'data_dir': DATASET_ROOT,
            'images_dir': 'train/images',
            'labels_dir': 'train/labels',
            'classes': CLASSES
        },
        dataloader_params={
            'batch_size': BATCH_SIZE,
            'num_workers': 2,
            'shuffle': True,
            'drop_last': False,
            'pin_memory': True
        }
    )
    
    # Validation dataloader
    val_data = coco_detection_yolo_format_val(
        dataset_params={
            'data_dir': DATASET_ROOT,
            'images_dir': 'val/images',
            'labels_dir': 'val/labels',
            'classes': CLASSES
        },
        dataloader_params={
            'batch_size': BATCH_SIZE,
            'num_workers': 2,
            'shuffle': False,
            'drop_last': False,
            'pin_memory': True
        }
    )
    
    return train_data, val_data

def train():
    """Main training function"""
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on device: {device}")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Classes: {CLASSES}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Input size: {INPUT_SIZE}")
    
    # Initialize trainer
    trainer = Trainer(
        experiment_name=EXPERIMENT_NAME,
        ckpt_root_dir=CHECKPOINT_DIR
    )
    
    # Load YOLO-NAS model
    # Options: yolo_nas_s, yolo_nas_m, yolo_nas_l
    # Starting with 's' (small) for faster training
    model = models.get(
        'yolo_nas_s',
        num_classes=NUM_CLASSES,
        pretrained_weights="coco"  # Use COCO pretrained weights for transfer learning
    )
    
    print("Model loaded successfully!")
    
    # Set up dataloaders
    print("Setting up dataloaders...")
    train_data, val_data = setup_dataloaders()
    print(f"Training samples: {len(train_data.dataset)}")
    print(f"Validation samples: {len(val_data.dataset)}")
    
    # Training parameters
    train_params = {
        'silent_mode': False,
        'average_best_models': False,  # Disabled due to PyTorch 2.8.0 compatibility issue
        'warmup_mode': 'linear_epoch_step',
        'warmup_initial_lr': 1e-6,
        'lr_warmup_epochs': 3,
        'initial_lr': 5e-4,
        'lr_mode': 'cosine',
        'cosine_final_lr_ratio': 0.1,
        'optimizer': 'AdamW',
        'optimizer_params': {'weight_decay': 0.0001},
        'zero_weight_decay_on_bias_and_bn': True,
        'ema': True,
        'ema_params': {'decay': 0.9, 'decay_type': 'threshold'},
        'max_epochs': EPOCHS,
        'mixed_precision': False,  # Set to True if using GPU with mixed precision support
        'loss': PPYoloELoss(
            use_static_assigner=False,
            num_classes=NUM_CLASSES,
            reg_max=16
        ),
        'valid_metrics_list': [
            DetectionMetrics_050(
                score_thres=0.1,
                top_k_predictions=300,
                num_cls=NUM_CLASSES,
                normalize_targets=True,
                post_prediction_callback=PPYoloEPostPredictionCallback(
                    score_threshold=0.01,
                    nms_top_k=1000,
                    max_predictions=300,
                    nms_threshold=0.7
                )
            )
        ],
        'metric_to_watch': 'mAP@0.50',
        'greater_metric_to_watch_is_better': True,
        'save_ckpt_epoch_list': [EPOCHS],  # Save checkpoint at the end
        'save_model': True
    }
    
    # Start training
    print("\nStarting training...")
    print("=" * 60)
    
    trainer.train(
        model=model,
        training_params=train_params,
        train_loader=train_data,
        valid_loader=val_data
    )
    
    print("=" * 60)
    print("Training completed!")
    print(f"Checkpoints saved in: {CHECKPOINT_DIR}/{EXPERIMENT_NAME}")
    
    # Get best checkpoint path
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, EXPERIMENT_NAME, 'ckpt_best.pth')
    if os.path.exists(best_ckpt_path):
        print(f"\nBest model checkpoint: {best_ckpt_path}")
    
    return trainer

if __name__ == "__main__":
    print("=" * 60)
    print("YOLO-NAS Training")
    print("=" * 60)
    
    # Create checkpoint directory
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # Run training
    trainer = train()
    
    print("\n" + "=" * 60)
    print("Training pipeline finished!")
    print("=" * 60)
