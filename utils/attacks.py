"""
Adversarial Attack Generation
Implements FGSM, PGD, and C&W attacks for testing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialAttacks:
    """Collection of adversarial attack methods."""
    
    @staticmethod
    def fgsm_attack(model, images, labels, epsilon=0.1):
        """
        Fast Gradient Sign Method (FGSM) attack.
        
        Args:
            model: Target model
            images: Input images
            labels: True labels
            epsilon: Perturbation magnitude
            
        Returns:
            Adversarial examples
        """
        images = images.clone().detach().requires_grad_(True)
        
        # Forward pass
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        
        # Backward pass
        model.zero_grad()
        loss.backward()
        
        # Create adversarial example
        data_grad = images.grad.data
        perturbed_images = images + epsilon * data_grad.sign()
        
        # Clamp to valid range
        perturbed_images = torch.clamp(perturbed_images, 0, 1)
        
        return perturbed_images.detach()
    
    @staticmethod
    def pgd_attack(model, images, labels, epsilon=0.1, alpha=0.01, num_iter=10):
        """
        Projected Gradient Descent (PGD) attack.
        
        Args:
            model: Target model
            images: Input images
            labels: True labels
            epsilon: Maximum perturbation
            alpha: Step size
            num_iter: Number of iterations
            
        Returns:
            Adversarial examples
        """
        perturbed_images = images.clone().detach()
        
        for _ in range(num_iter):
            perturbed_images.requires_grad = True
            outputs = model(perturbed_images)
            loss = F.cross_entropy(outputs, labels)
            
            model.zero_grad()
            loss.backward()
            
            # Update
            data_grad = perturbed_images.grad.data
            perturbed_images = perturbed_images.detach() + alpha * data_grad.sign()
            
            # Project back to epsilon ball
            perturbation = torch.clamp(perturbed_images - images, -epsilon, epsilon)
            perturbed_images = torch.clamp(images + perturbation, 0, 1)
        
        return perturbed_images.detach()
    
    @staticmethod
    def random_noise_attack(images, epsilon=0.1):
        """
        Random noise attack (baseline).
        
        Args:
            images: Input images
            epsilon: Noise magnitude
            
        Returns:
            Noisy images
        """
        noise = torch.randn_like(images) * epsilon
        noisy_images = images + noise
        return torch.clamp(noisy_images, 0, 1)
    
    @staticmethod
    def carlini_wagner_l2(model, images, labels, c=1.0, kappa=0, max_iter=100, 
                          learning_rate=0.01):
        """
        Simplified Carlini-Wagner L2 attack.
        
        Args:
            model: Target model
            images: Input images
            labels: True labels
            c: Weight of adversarial loss
            kappa: Confidence parameter
            max_iter: Maximum iterations
            learning_rate: Optimization learning rate
            
        Returns:
            Adversarial examples
        """
        batch_size = images.shape[0]
        
        # Initialize perturbation
        delta = torch.zeros_like(images, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=learning_rate)
        
        for _ in range(max_iter):
            adv_images = torch.clamp(images + delta, 0, 1)
            outputs = model(adv_images)
            
            # C&W loss
            real = outputs.gather(1, labels.unsqueeze(1))
            other = outputs.clone()
            other.scatter_(1, labels.unsqueeze(1), -1e10)
            other_max = other.max(1)[0]
            
            # f-function
            f = torch.clamp(real.squeeze() - other_max + kappa, min=0)
            
            # Total loss
            l2_loss = torch.norm(delta.view(batch_size, -1), p=2, dim=1)
            loss = torch.mean(l2_loss + c * f)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        return torch.clamp(images + delta, 0, 1).detach()


def generate_adversarial_dataset(model, dataloader, attack_type='fgsm', 
                                 epsilon=0.1, max_samples=1000):
    """
    Generate adversarial examples from a dataset.
    
    Args:
        model: Target model
        dataloader: DataLoader with clean examples
        attack_type: Type of attack ('fgsm', 'pgd', 'random', 'cw')
        epsilon: Attack strength
        max_samples: Maximum number of samples to generate
        
    Returns:
        tuple: (clean_images, adversarial_images, labels)
    """
    model.eval()
    
    clean_images_list = []
    adv_images_list = []
    labels_list = []
    
    attack_fn = {
        'fgsm': AdversarialAttacks.fgsm_attack,
        'pgd': AdversarialAttacks.pgd_attack,
        'random': AdversarialAttacks.random_noise_attack,
        'cw': AdversarialAttacks.carlini_wagner_l2
    }
    
    count = 0
    for images, labels in dataloader:
        if count >= max_samples:
            break
            
        # Generate adversarial examples
        if attack_type == 'random':
            adv_images = attack_fn[attack_type](images, epsilon)
        elif attack_type == 'cw':
            adv_images = attack_fn[attack_type](model, images, labels)
        else:
            adv_images = attack_fn[attack_type](model, images, labels, epsilon)
        
        clean_images_list.append(images)
        adv_images_list.append(adv_images)
        labels_list.append(labels)
        
        count += len(images)
    
    clean_images = torch.cat(clean_images_list, dim=0)
    adv_images = torch.cat(adv_images_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    
    return clean_images, adv_images, all_labels
