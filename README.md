# Semantic Segmentation Pipeline using U-Net (PyTorch)

## Project Overview

Developed a complete semantic segmentation pipeline by implementing the U-Net architecture from scratch in PyTorch for multiclass pet segmentation on the Oxford-IIIT Pet Dataset.

The project focused on understanding and engineering every component of a modern computer vision workflow, including custom neural network architecture design, loss function engineering, training optimization, evaluation metrics, inference benchmarking, and deployment preparation.

Unlike framework-level implementations, all major building blocks of the network and training pipeline were developed, debugged, and validated manually.

---

## Problem Statement

Semantic segmentation requires assigning a class label to every pixel in an image. The objective of this project was to accurately segment pet images into:

- Foreground (Pet)
- Background
- Boundary

using a custom-built U-Net architecture trained on the Oxford-IIIT Pet Dataset.

---

## Architecture

Implemented a complete U-Net architecture from scratch consisting of:

### Encoder
- Multiple convolution blocks
- Feature extraction at different spatial scales
- Max-pooling based downsampling

### Bottleneck
- High-level feature representation
- Deepest network layer

### Decoder
- Transposed convolutions for upsampling
- Feature reconstruction
- Skip connections for preserving spatial information

### Skip Connections
- Connected encoder and decoder feature maps
- Improved localization accuracy
- Preserved fine-grained object details

---

## Technical Highlights

### Architecture Engineering

- Implemented a **7.7 Million parameter U-Net architecture** completely from scratch in PyTorch.
- Built custom:
  - Convolution Blocks
  - Encoder Blocks
  - Decoder Blocks
  - Bottleneck Module
- Implemented skip connections for spatial feature preservation.
- Designed the architecture for multiclass semantic segmentation.

---

### Data Pipeline Engineering

- Integrated Oxford-IIIT Pet Dataset.
- Developed an end-to-end PyTorch data loading pipeline.
- Built preprocessing workflows for images and segmentation masks.
- Applied nearest-neighbor interpolation to preserve categorical labels during resizing.
- Implemented train, validation, and official test data pipelines.
- Automated batch generation using DataLoaders for efficient GPU training.

---

### Loss Function Engineering

Designed and debugged a hybrid segmentation objective consisting of:

#### Cross Entropy Loss
Used for multiclass pixel-wise classification.

#### Custom Multiclass Dice Loss
Implemented from scratch to improve segmentation overlap quality and address class imbalance.

#### Hybrid Objective

```python
Loss = CrossEntropyLoss + DiceLoss
```

This combination improved training stability and segmentation quality compared to using Cross Entropy alone.

---

### Training & Evaluation Pipeline

Implemented:

- GPU training on Google Colab
- Checkpoint saving/loading
- Validation monitoring
- Prediction visualization
- Metric-based model selection

Evaluation metrics:

- Pixel Accuracy
- Dice Score
- Mean Intersection over Union (mIoU)

---

## Challenges Solved

### Tensor Shape Debugging

Resolved multiple encoder-decoder tensor mismatch issues while implementing skip connections and upsampling paths.

### Segmentation Mask Processing

Identified and fixed preprocessing errors caused by applying image normalization techniques to categorical segmentation masks.

### Prediction Collapse

Diagnosed and resolved all-black prediction outputs by debugging:

- Logits
- Softmax probabilities
- Mask encodings
- Thresholding operations

### Custom Dice Loss

Implemented and validated a multiclass Dice Loss from scratch and integrated it into the training pipeline.

### Model Selection

Evaluated multiple checkpoints and selected the best-performing model based on validation metrics instead of training duration alone.

---

## Training Progression

To analyze convergence behavior, multiple checkpoints were evaluated.

### Validation Performance

| Epochs | Pixel Accuracy | Dice Score | mIoU |
|---------|---------:|---------:|---------:|
| 10 | 84.01% | 75.75% | 63.27% |
| 30 | **86.17%** | **79.11%** | **67.43%** |
| 50 | 85.85% | 78.10% | 66.28% |

### Observations

- Significant performance improvement between 10 and 30 epochs.
- Validation mIoU improved by more than 4 percentage points.
- Performance peaked at 30 epochs.
- Additional training beyond 30 epochs resulted in slight performance degradation.
- The 30-epoch checkpoint was selected as the final model.

---

## Final Test Results

The best-performing checkpoint was evaluated on the official Oxford-IIIT Pet test split.

| Metric | Score |
|---------|---------:|
| Pixel Accuracy | **86.64%** |
| Dice Score | **79.84%** |
| Mean IoU (mIoU) | **68.36%** |

### Generalization Analysis

The model achieved slightly better results on the official test set than on the validation set, indicating:

- Strong feature learning
- Minimal overfitting
- Good generalization capability

---

## Performance Benchmarking

Inference performance was profiled on an NVIDIA T4 GPU using a 256×256 input resolution.

| Metric | Value |
|---------|---------:|
| Parameters | **7,697,475 (~7.7M)** |
| Average Latency | **14.50 ms** |
| Throughput | **68.98 FPS** |
| Latency Std. Dev. | **0.11 ms** |
| Hardware | **NVIDIA T4 GPU** |

The model is capable of processing approximately 69 images per second while maintaining competitive segmentation performance.

---

## Project Structure

```text
unet_base/
│
├── models/
│   ├── encoder.py
│   ├── decoder.py
│   ├── Bottleneck.py
│   ├── convblock.py
│   └── Unet.py
│
├── training/
│   └── DiceLoss.py
│
├── notebooks/
│   └── training_and_evaluation.ipynb
│
├── datasets/
│
└── checkpoints/
```

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Google Colab
- CUDA
- NVIDIA T4 GPU

---

## Skills Demonstrated

### Deep Learning
- CNNs
- U-Net
- Encoder-Decoder Networks
- Skip Connections

### Computer Vision
- Semantic Segmentation
- Pixel-wise Classification
- Mask Processing

### Machine Learning Engineering
- Data Pipeline Development
- Loss Function Design
- Experiment Tracking
- Model Evaluation
- Checkpoint Management

### Performance Engineering
- Inference Benchmarking
- Latency Profiling
- Throughput Analysis

---

## Key Takeaways

Through this project, I gained practical experience in:

- Building neural network architectures from scratch
- Designing custom loss functions
- Debugging complex training pipelines
- Evaluating segmentation models using industry-standard metrics
- Benchmarking inference performance
- Developing production-oriented computer vision workflows

---

## Future Work

This project serves as the foundation for implementing **Denoising Diffusion Probabilistic Models (DDPMs)** from scratch.

Planned next steps:

- Forward Diffusion Process
- Noise Scheduling
- Reverse Diffusion Sampling
- Noise Prediction Networks
- DDPM Training Pipeline
- Image Generation using Diffusion Models

The goal is to extend the U-Net architecture developed in this project into the denoising backbone used by modern diffusion-based generative AI systems.
