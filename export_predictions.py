"""
Export YOLO-NAS predictions in various data formats
Saves predictions as: YOLO format, JSON, and CSV
"""

import os
import argparse
import torch
import numpy as np
import json
import csv
from pathlib import Path

# Fix for PyTorch 2.8.0 compatibility with super-gradients
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar
])

from super_gradients.training import models
from PIL import Image

# Model configuration
CHECKPOINT_DIR = 'checkpoints/yolo_nas_box_detection'
CLASSES = ['box_low', 'box_med', 'box_high']
NUM_CLASSES = len(CLASSES)

def load_trained_model(checkpoint_path=None):
    """Load the trained YOLO-NAS model from checkpoint"""
    
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'ckpt_best.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(CHECKPOINT_DIR, 'average_model.pth')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found in {CHECKPOINT_DIR}. "
                "Please train the model first using train_yolo_nas.py"
            )
    
    print(f"Loading model from: {checkpoint_path}")
    
    model = models.get(
        'yolo_nas_s',
        num_classes=NUM_CLASSES,
        checkpoint_path=checkpoint_path
    )
    
    model.eval()
    print("Model loaded successfully!")
    return model

def convert_to_yolo_format(bbox, img_width, img_height):
    """
    Convert xyxy bounding box to YOLO format (normalized xywh)
    
    Args:
        bbox: [x1, y1, x2, y2] in pixel coordinates
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        [x_center, y_center, width, height] normalized to [0, 1]
    """
    x1, y1, x2, y2 = bbox
    
    # Calculate center and dimensions
    x_center = (x1 + x2) / 2.0 / img_width
    y_center = (y1 + y2) / 2.0 / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return [x_center, y_center, width, height]

def predict_and_export(model, image_path, output_dir, conf_threshold=0.35, save_formats=['yolo', 'json', 'csv']):
    """
    Run prediction and export in multiple formats
    
    Args:
        model: Loaded YOLO-NAS model
        image_path: Path to input image
        output_dir: Directory to save exports
        conf_threshold: Confidence threshold
        save_formats: List of formats to save ['yolo', 'json', 'csv']
    """
    
    print(f"\nProcessing: {image_path}")
    
    # Get image dimensions
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Run prediction
    predictions = model.predict(image_path, conf=conf_threshold)
    
    # Extract predictions
    detections = []
    
    # Handle both single image and batch predictions
    if hasattr(predictions, '_images_prediction_lst'):
        # Batch prediction case
        if len(predictions._images_prediction_lst) > 0:
            pred = predictions._images_prediction_lst[0]
            if hasattr(pred, 'prediction'):
                bboxes = pred.prediction.bboxes_xyxy
                labels = pred.prediction.labels
                confidences = pred.prediction.confidence
            else:
                bboxes, labels, confidences = [], [], []
        else:
            bboxes, labels, confidences = [], [], []
    else:
        # Single image prediction case  
        if hasattr(predictions, 'prediction'):
            bboxes = predictions.prediction.bboxes_xyxy
            labels = predictions.prediction.labels
            confidences = predictions.prediction.confidence
        else:
            bboxes, labels, confidences = [], [], []
    
    if len(bboxes) > 0:
        for bbox, label, conf in zip(bboxes, labels, confidences):
            class_id = int(label)
            class_name = CLASSES[class_id]
            
            # Convert bbox to YOLO format
            yolo_bbox = convert_to_yolo_format(bbox, img_width, img_height)
            
            detection = {
                'class_id': class_id,
                'class_name': class_name,
                'confidence': float(conf),
                'bbox_xyxy': [float(x) for x in bbox],  # [x1, y1, x2, y2]
                'bbox_yolo': yolo_bbox,  # [x_center, y_center, width, height]
                'image_width': img_width,
                'image_height': img_height
            }
            detections.append(detection)
    
    # Get base filename
    base_name = Path(image_path).stem
    
    # Save in requested formats
    os.makedirs(output_dir, exist_ok=True)
    
    if 'yolo' in save_formats:
        save_yolo_format(detections, os.path.join(output_dir, f"{base_name}.txt"))
    
    if 'json' in save_formats:
        save_json_format(detections, image_path, os.path.join(output_dir, f"{base_name}.json"))
    
    if 'csv' in save_formats:
        save_csv_format(detections, image_path, os.path.join(output_dir, f"{base_name}.csv"))
    
    print(f"  Found {len(detections)} detections")
    print(f"  Saved to: {output_dir}/")
    
    return detections

def save_yolo_format(detections, output_path):
    """Save predictions in YOLO format (one line per detection)"""
    with open(output_path, 'w') as f:
        for det in detections:
            # YOLO format: class_id x_center y_center width height
            line = f"{det['class_id']} {' '.join(map(str, det['bbox_yolo']))}\n"
            f.write(line)

def save_json_format(detections, image_path, output_path):
    """Save predictions in JSON format with full details"""
    data = {
        'image_path': image_path,
        'image_width': detections[0]['image_width'] if detections else 0,
        'image_height': detections[0]['image_height'] if detections else 0,
        'num_detections': len(detections),
        'detections': [
            {
                'class_id': det['class_id'],
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'bbox': {
                    'x1': det['bbox_xyxy'][0],
                    'y1': det['bbox_xyxy'][1],
                    'x2': det['bbox_xyxy'][2],
                    'y2': det['bbox_xyxy'][3],
                    'x_center_norm': det['bbox_yolo'][0],
                    'y_center_norm': det['bbox_yolo'][1],
                    'width_norm': det['bbox_yolo'][2],
                    'height_norm': det['bbox_yolo'][3]
                }
            }
            for det in detections
        ]
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

def save_csv_format(detections, image_path, output_path):
    """Save predictions in CSV format"""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'image_path', 'class_id', 'class_name', 'confidence',
            'x1', 'y1', 'x2', 'y2',
            'x_center_norm', 'y_center_norm', 'width_norm', 'height_norm'
        ])
        
        for det in detections:
            writer.writerow([
                image_path,
                det['class_id'],
                det['class_name'],
                det['confidence'],
                det['bbox_xyxy'][0],
                det['bbox_xyxy'][1],
                det['bbox_xyxy'][2],
                det['bbox_xyxy'][3],
                det['bbox_yolo'][0],
                det['bbox_yolo'][1],
                det['bbox_yolo'][2],
                det['bbox_yolo'][3]
            ])

def process_folder(model, folder_path, output_dir, conf_threshold=0.35, save_formats=['yolo', 'json', 'csv']):
    """Process all images in a folder"""
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # Get all image files
    image_files = [
        os.path.join(folder_path, f) for f in os.listdir(folder_path)
        if os.path.splitext(f.lower())[1] in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {folder_path}")
        return
    
    print(f"\nFound {len(image_files)} images to process")
    print(f"Output directory: {output_dir}")
    print(f"Save formats: {', '.join(save_formats)}")
    
    all_detections = []
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}]", end=" ")
        detections = predict_and_export(model, image_path, output_dir, conf_threshold, save_formats)
        all_detections.extend(detections)
    
    # Create summary CSV for all images
    if 'csv' in save_formats:
        summary_path = os.path.join(output_dir, '_summary_all_predictions.csv')
        with open(summary_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'image_path', 'class_id', 'class_name', 'confidence',
                'x1', 'y1', 'x2', 'y2',
                'x_center_norm', 'y_center_norm', 'width_norm', 'height_norm'
            ])
            
            for det in all_detections:
                writer.writerow([
                    det.get('image_path', 'N/A'),
                    det['class_id'],
                    det['class_name'],
                    det['confidence'],
                    det['bbox_xyxy'][0],
                    det['bbox_xyxy'][1],
                    det['bbox_xyxy'][2],
                    det['bbox_xyxy'][3],
                    det['bbox_yolo'][0],
                    det['bbox_yolo'][1],
                    det['bbox_yolo'][2],
                    det['bbox_yolo'][3]
                ])
        print(f"\n✓ Summary CSV saved: {summary_path}")
    
    print(f"\n✓ All predictions exported!")
    print(f"  Total detections: {len(all_detections)}")

def main():
    parser = argparse.ArgumentParser(description='Export YOLO-NAS predictions as data')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--folder', type=str, help='Path to folder containing images')
    parser.add_argument('--output', type=str, required=True, help='Output directory for predictions')
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--conf', type=float, default=0.35, help='Confidence threshold (default: 0.35)')
    parser.add_argument('--formats', nargs='+', default=['yolo', 'json', 'csv'],
                       choices=['yolo', 'json', 'csv'],
                       help='Output formats (default: yolo json csv)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLO-NAS Prediction Export")
    print("=" * 60)
    
    # Load model
    model = load_trained_model(args.checkpoint)
    
    print(f"\nModel classes: {CLASSES}")
    print(f"Confidence threshold: {args.conf}")
    print(f"Output formats: {', '.join(args.formats)}")
    
    # Process images
    if args.image:
        predict_and_export(model, args.image, args.output, args.conf, args.formats)
    elif args.folder:
        process_folder(model, args.folder, args.output, args.conf, args.formats)
    else:
        print("\nError: Please specify either --image or --folder")
        parser.print_help()
        return
    
    print("\n" + "=" * 60)
    print("Export completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
