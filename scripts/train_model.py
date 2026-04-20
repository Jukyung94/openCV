import argparse
from pathlib import Path
from ultralytics import YOLO

def train_model(data_yaml_path, epochs=50, batch_size=8, device=0, patience=20):
    """
    Train YOLOv8n model on custom dataset
    
    Args:
        data_yaml_path: Path to data.yaml configuration file
        epochs: Number of training epochs (default: 50)
        batch_size: Batch size for training (default: 8)
        device: GPU device (0 for GPU, 'cpu' for CPU)
        patience: Early stopping patience (default: 20)
    """
    
    print("="*60)
    print("YOLOv8 Model Training")
    print("="*60)
    
    data_yaml_path = Path(data_yaml_path)
    
    if not data_yaml_path.exists():
        print(f"Error: data.yaml not found at {data_yaml_path}")
        return
    
    print(f"\nDataset config: {data_yaml_path}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Device: {device}")
    print(f"Early stopping patience: {patience}\n")
    
    # Load YOLOv8n model
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    
    # Train the model
    print("Starting training...\n")
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        batch=batch_size,
        device=device,
        patience=patience,
        verbose=True,
        project='runs',
        name='cap_detection',
        exist_ok=False,
        imgsz=640,
        augment=True,
        mosaic=1.0,
        flipud=0.5,
        fliplr=0.5,
        degrees=10,
        translate=0.1,
        scale=0.5,
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    # Model path
    model_path = Path(results.save_dir) / 'weights' / 'best.pt'
    print(f"Best model saved to: {model_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train YOLOv8 model')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--device', default='cpu', help='GPU device (0) or CPU (cpu)')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    
    args = parser.parse_args()
    
    # Path to data.yaml
    script_dir = Path(__file__).parent
    data_yaml = script_dir / 'data.yaml'
    
    if not data_yaml.exists():
        print(f"Error: {data_yaml} not found!")
        print("Please ensure data.yaml is in the scripts/ directory")
        exit(1)
    
    train_model(
        data_yaml,
        epochs=args.epochs,
        batch_size=args.batch,
        device=args.device,
        patience=args.patience
    )
