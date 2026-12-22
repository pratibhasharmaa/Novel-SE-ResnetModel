# Spectral SE-ResNet for EEG Anomaly Detection

An unsupervised deep learning project that looks for unusual EEG signals in the
frequency domain. The model converts each signal with a Fast Fourier Transform
(FFT), rebuilds it, and flags signals with high reconstruction error.

## Objectives

- Build a time-domain baseline (Conv-BiLSTM autoencoder).
- Build a frequency-domain model with Squeeze-and-Excitation (SE) and residual blocks.
- Compare the two using reconstruction error.

## Dataset

[Alljoined/05_125](https://huggingface.co/datasets/Alljoined/05_125) from
Hugging Face: EEG recorded while people viewed images.

Each signal is z-score normalised and cut or padded to a fixed length
(256 values for the baseline, 512 for the proposed model).

## Model

```
EEG (512) -> FFT -> Dense 128 + SE + residual
                 -> Dense 64  + SE + residual
                 -> Dense 32  + SE
                 -> Dense 2 -> inverse FFT -> rebuilt EEG (512)
```

## Results

| Model | MAE | RMSE | Std. dev. of MAE |
|---|---|---|---|
| Conv-BiLSTM (baseline) | 0.217691 | 0.307228 | 0.123832 |
| **Spectral SE-ResNet** | **0.004378** | **0.005542** | **0.000896** |

The proposed model's MAE is about 50 times lower than the baseline's.

| Error statistic (Spectral SE-ResNet) | Value |
|---|---|
| Skewness | 2.00 |
| Kurtosis | 9.92 |
| Samples flagged (IQR threshold) | about 4% |

**Note:** the two models used different signal lengths and training steps, so
the comparison is indicative only.

## How to run

1. Open `SE-RESNET_MODEL.ipynb` in Google Colab.
2. Select a GPU runtime (a T4 was used).
3. Run the cells in order. The dataset downloads automatically.

**Tools:** Python, TensorFlow/Keras, NumPy, Pandas, SciPy, Matplotlib,
Hugging Face Datasets.

## Future work
- Optimise for real-time use.
