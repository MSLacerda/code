# Parkinson's Disease Classification from Speech Signals

A Master's degree research project investigating the automatic classification of Parkinson's disease using speech signals and recurrent neural networks with attention mechanisms.

## Abstract

Parkinson's disease is a degenerative neurological condition characterized by reduced dopamine production, leading to motor and non-motor symptoms. Speech alterations are promising biomarkers for early diagnosis, motivating this study to investigate the impact of feature extraction window size and different recurrent neural network architectures, with and without multi-head attention mechanisms, in the automatic classification of Parkinson's disease from speech signals. The models use Mel Frequency Cepstral Coefficients as input, capturing acoustic patterns of speech. Statistical analyses confirmed that multi-head attention significantly improves the performance of Bidirectional Long Short-Term Memory (BiLSTM) models, particularly with 1,200-frame windows (F1-score=0.7468; ROC-AUC=0.7848). However, in Bidirectional Gated Recurrent Units (BiGRU) models, multi-head attention did not show significant improvement, indicating that attention impact depends on the underlying architecture. Cross-validation assessments (5-fold) confirmed result robustness, with the BiLSTM model using multi-head attention (2 heads, 1200 frames) achieving stable average performance (F1-score=0.870), despite data heterogeneity. These findings reinforce the feasibility of recurrent neural networks with attention for early detection of Parkinson's disease, highlighting the importance of balancing window size and model complexity.

## Project Overview

This project implements and evaluates various recurrent neural network architectures for the automatic classification of Parkinson's disease from speech signals. The research focuses on:

- **Feature Extraction**: Mel Frequency Cepstral Coefficients (MFCCs) for acoustic pattern capture
- **Model Architectures**: Bidirectional LSTM and GRU with and without multi-head attention
- **Window Size Analysis**: Investigation of optimal feature extraction window sizes
- **Performance Evaluation**: Comprehensive metrics including F1-score, ROC-AUC, and cross-validation

## Key Findings

- **Multi-head attention significantly improves BiLSTM performance** (F1-score=0.7468, ROC-AUC=0.7848)
- **Optimal window size**: 1,200 frames for best performance
- **Architecture dependency**: Attention benefits vary between LSTM and GRU models
- **Robust performance**: 5-fold cross-validation confirms result stability (F1-score=0.870)

## Project Structure

```
├── src/
│   ├── models.py              # Neural network model implementations
│   ├── train.py               # Training and evaluation pipeline
│   ├── evaluation.py          # Model evaluation metrics
│   ├── data_utils.py          # Data loading and preprocessing
│   ├── data_utils_v2.py       # Enhanced data utilities
│   └── data_utils_v3.py       # Additional data processing features
├── notebooks/
│   └── rnn_experiments_trials.ipynb  # Experimental trials and analysis
└── README.md                  # This file
```

## Model Architectures

### 1. MultiHeadAttentionThenLSTMClassifier
- Bidirectional LSTM with multi-head self-attention
- Processes attended features through LSTM layers
- Achieves best performance with 2 attention heads

### 2. MultiHeadAttentionThenGRUClassifier
- Bidirectional GRU with multi-head self-attention
- Alternative architecture for comparison
- Shows different attention impact patterns

### 3. Additional Models
- Various fusion models for spectrogram and wav2vec features
- Attention fusion and layer normalization variants
- Classical feature integration models

## Features

### Audio Processing
- **MFCC Extraction**: 13-dimensional MFCC coefficients
- **Spectral Features**: Centroid and bandwidth analysis
- **Data Augmentation**: Time stretching, pitch shifting, gain adjustment
- **Voice Activity Detection**: Automatic silence removal

### Model Training
- **AdamW Optimizer**: With weight decay for regularization
- **Learning Rate Scheduling**: ReduceLROnPlateau for adaptive learning
- **Class Weight Balancing**: Handles imbalanced datasets
- **Early Stopping**: Prevents overfitting with patience mechanism

### Evaluation Metrics
- **Accuracy**: Overall classification accuracy
- **Precision**: Positive predictive value
- **Recall**: Sensitivity/true positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve

## Installation

### Prerequisites
- Python 3.8+
- PyTorch
- torchaudio
- librosa
- scikit-learn
- wandb (for experiment tracking)
- transformers (for wav2vec features)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd parkinson-speech-classification

# Install dependencies
pip install torch torchaudio librosa scikit-learn wandb transformers evaluate tqdm numpy
```

## Usage

### Training a Model

```python
from src.models import MultiHeadAttentionThenLSTMClassifier
from src.train import train_and_evaluate_model
from src.data_utils import AudioDataset

# Initialize model
model_class = MultiHeadAttentionThenLSTMClassifier
input_dim = 13  # MFCC features
hidden_dim = 128
num_layers = 2
num_labels = 2  # Binary classification
num_heads = 2

# Training parameters
learning_rate = 1e-4
num_epochs = 25
patience = 5

# Train model
model, metrics, best_metric = train_and_evaluate_model(
    model_class=model_class,
    train_loader=train_loader,
    val_loader=val_loader,
    input_dim=input_dim,
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    num_labels=num_labels,
    num_heads=num_heads,
    learning_rate=learning_rate,
    num_epochs=num_epochs,
    patience=patience,
    window_size_ms=1200,  # Optimal window size
    hop_length=512
)
```

### Loading a Trained Model

```python
from src.train import load_model

# Load saved model
model = load_model(
    model_class=MultiHeadAttentionThenLSTMClassifier,
    model_path="best_model.pth",
    input_dim=13,
    hidden_dim=128,
    num_layers=2,
    num_labels=2,
    num_heads=2
)
```

### Data Preparation

```python
from src.data_utils import AudioDataset

# Create dataset
dataset = AudioDataset(
    data_dir="path/to/audio/files",
    label=label_mapping,
    fixed_length=1200,  # frames
    augment=True,  # Enable data augmentation
    transform=audio_transforms
)
```

## Experiment Tracking

The project uses Weights & Biases (wandb) for experiment tracking:

- **Model configurations**: Architecture parameters, hyperparameters
- **Training metrics**: Loss curves, validation performance
- **Model comparisons**: Performance across different architectures
- **Hyperparameter optimization**: Learning rate, window size, attention heads

## Results

### Best Performing Model
- **Architecture**: BiLSTM with Multi-Head Attention
- **Attention Heads**: 2
- **Window Size**: 1,200 frames
- **F1-Score**: 0.7468
- **ROC-AUC**: 0.7848
- **Cross-validation F1**: 0.870

### Key Insights
1. **Attention Mechanism**: Significantly improves BiLSTM but not BiGRU performance
2. **Window Size**: 1,200 frames optimal for feature extraction
3. **Architecture Choice**: LSTM with attention provides best balance of performance and stability
4. **Data Robustness**: Cross-validation confirms consistent performance across data splits

## Contributing

This is a research project for a Master's degree. For questions or collaboration opportunities, please contact the author.

## License

This project is for academic research purposes. Please cite appropriately if using this work.

## Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{parkinson_speech_classification,
  title={Automatic Classification of Parkinson's Disease from Speech Signals using Recurrent Neural Networks with Attention Mechanisms},
  author={[Your Name]},
  school={[Your University]},
  year={2024},
  type={Master's Thesis}
}
```

## Acknowledgments

- Research supervisors and advisors
- Dataset providers
- Open-source community for PyTorch, librosa, and other tools
- Academic institutions supporting this research 