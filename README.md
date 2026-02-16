# NO2 Data Transformation and PDF Learning

## Overview

This project performs probability density function (PDF) estimation on transformed NO2 concentration data from the India Air Quality dataset using two different approaches: parametric estimation and generative adversarial networks (GANs).

## Dataset

- Source: India Air Quality Data
- Feature: NO2 (Nitrogen Dioxide) concentration
- Link: https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data

## Tasks

### Task 1: Parametric PDF Estimation

Transform NO2 data using:
```
z = x + arcsin(br * x)
```

Where:
- ar = 0.05 * (roll_number mod 7)
- br = 0.3 * (roll_number mod 5 + 1)

Estimate parameters (λ, μ, c) for the probability density function:
```
p(z) = c * exp(-λ(z-μ)²)
```

Using curve fitting on histogram data.

### Task 2: GAN-based PDF Learning

Transform NO2 data using:
```
z = x + a_r * sin(b_r * x)
```

Where:
- a_r = 0.5 * (roll_number mod 7)
- b_r = 0.3 * (roll_number mod 5 + 1)

Train a Generative Adversarial Network to learn the probability distribution without assuming any parametric form. The generator learns to produce samples from the transformed distribution.

## Implementation

**Roll Number:** 102303213

**Architecture:**
- Generator: 32 -> 64 -> 64 -> 1
- Discriminator: 1 -> 64 -> 64 -> 1
- Training: 100 epochs, batch size 512
- Optimizer: Adam (lr=0.0002)

**PDF Estimation:**
- Kernel Density Estimation (KDE) on generated samples
- Kolmogorov-Smirnov test for distribution quality

## Files

- `no2_transformation_analysis.ipynb` - Main notebook with all implementations
- `india-air-quality-data/data.csv` - Dataset
- `transformation_analysis.png` - Parametric PDF visualizations
- `gan_pdf_analysis.png` - GAN PDF visualizations
- `submission_parameters.txt` - Estimated parameters for submission

## Requirements

```
pandas
numpy
scipy
matplotlib
torch
scikit-learn
```

## Usage

Run all cells in the notebook sequentially. The notebook will:
1. Load and preprocess NO2 data
2. Perform data transformations
3. Estimate PDF parameters using curve fitting
4. Train GAN to learn distribution
5. Generate visualizations and results

## Results

The notebook outputs:
- Transformation parameters based on roll number
- Estimated PDF parameters (λ, μ, c)
- GAN training loss curves
- Distribution comparison plots
- Quality metrics (KS statistic, mode coverage)
- Training stability observations
