"""
Train All Models Script
Trains MNIST and CIFAR-10 models for the 60% milestone demo
"""

import torch
import torch.nn as nn
import os
from tqdm import tqdm

from datasets import get_mnist_loaders, get_cifar10_loaders
from models import SimpleCNN_MNIST, SimpleCNN_CIFAR10, ResNet18, VGG11


def train_model(model, train_loader, test_loader, epochs, lr, device, model_name):
    """
    Train a single model
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        test_loader: Test data loader
        epochs: Number of epochs
        lr: Learning rate
        device: Device to train on
        model_name: Name for saving
        
    Returns:
        Trained model
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    best_accuracy = 0.0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{train_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        # Evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_accuracy = 100. * test_correct / test_total
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Accuracy: {100.*train_correct/train_total:.2f}%')
        print(f'  Test Accuracy: {test_accuracy:.2f}%')
        
        # Save best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            os.makedirs('trained_models', exist_ok=True)
            torch.save(model.state_dict(), f'trained_models/{model_name}.pth')
            print(f'  ✓ Saved best model (Accuracy: {best_accuracy:.2f}%)')
    
    print(f'\nBest Test Accuracy: {best_accuracy:.2f}%')
    return model


def main():
    """Main training function"""
    print("="*60)
    print("ADVERSARIAL DETECTION SYSTEM - MODEL TRAINING")
    print("60% Milestone Implementation")
    print("="*60)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Training configuration
    config = {
        'mnist': {
            'epochs': 1,
            'batch_size': 64,
            'lr': 0.001
        },
        'cifar10': {
            'epochs': 1,
            'batch_size': 128,
            'lr': 0.001
        }
    }
    
    # ==========================================
    # 1. TRAIN MNIST MODEL
    # ==========================================
    print("\n" + "="*60)
    print("1. TRAINING MNIST MODEL")
    print("="*60)
    
    print("\nLoading MNIST dataset...")
    mnist_train_loader, mnist_test_loader = get_mnist_loaders(
        batch_size=config['mnist']['batch_size']
    )
    print(f"✓ Loaded {len(mnist_train_loader.dataset)} training samples")
    print(f"✓ Loaded {len(mnist_test_loader.dataset)} test samples")
    
    mnist_model = SimpleCNN_MNIST()
    train_model(
        model=mnist_model,
        train_loader=mnist_train_loader,
        test_loader=mnist_test_loader,
        epochs=config['mnist']['epochs'],
        lr=config['mnist']['lr'],
        device=device,
        model_name='mnist_cnn'
    )
    
    # ==========================================
    # 2. TRAIN CIFAR-10 SIMPLE CNN
    # ==========================================
    print("\n" + "="*60)
    print("2. TRAINING CIFAR-10 SIMPLE CNN")
    print("="*60)
    
    print("\nLoading CIFAR-10 dataset...")
    cifar_train_loader, cifar_test_loader = get_cifar10_loaders(
        batch_size=config['cifar10']['batch_size']
    )
    print(f"✓ Loaded {len(cifar_train_loader.dataset)} training samples")
    print(f"✓ Loaded {len(cifar_test_loader.dataset)} test samples")
    
    cifar_simple_model = SimpleCNN_CIFAR10()
    train_model(
        model=cifar_simple_model,
        train_loader=cifar_train_loader,
        test_loader=cifar_test_loader,
        epochs=config['cifar10']['epochs'],
        lr=config['cifar10']['lr'],
        device=device,
        model_name='cifar10_cnn'
    )
    

    # ==========================================
    # SUMMARY
    # ==========================================
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    
    print("\nTrained Models:")
    print("  ✓ trained_models/mnist_cnn.pth")
    print("  ✓ trained_models/cifar10_cnn.pth")

    
    print("\nYou can now:")
    print("  1. Run the demo: python demo_60.py")
    print("  2. Start the web interface: python web/app.py")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
