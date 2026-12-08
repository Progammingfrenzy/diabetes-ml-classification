# diabetes-ml-classification
# FT-Transformer for Diabetes Classification

**Course:** CAP 5610 – Machine Learning  
**Author:** Aisha Khwaja

## 1. Project Overview

This implementation uses a Feature Tokenizer Transformer (FT-Transformer) to classify individuals into three diabetes categories: No Diabetes, Prediabetes, and Diabetes. The experiments investigate the effects of class weighting and architectural modifications on classification performance.

## 2. Requirements

- Python 3
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Google Colab or Jupyter Notebook

A GPU runtime is recommended for model training.

## 3. Dataset

The project uses the Diabetes Health Indicators dataset based on BRFSS 2015.

Required dataset file:

`diabetes_012_health_indicators_BRFSS2015.csv`

The dataset contains 253,680 observations and 21 input features. It is not included in the code submission and must be downloaded separately.

## 4. Execution Instructions

1. Open the provided FT-Transformer notebook in Google Colab.
2. Connect to a runtime, preferably with GPU acceleration.
3. Upload the dataset to the runtime or access it through Google Drive.
4. Update the dataset file path in the notebook if necessary.
5. Install any missing dependencies.
6. Run the notebook cells sequentially to preprocess the data, train the model, evaluate performance, and generate visualizations.

## 5. Selected Model Configuration

| Parameter | Value |
|---|---|
| Embedding dimension | 32 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Learning rate | 0.001 |
| Batch size | 256 |
| Epochs | 3 |
| Optimizer | AdamW |
| Class-weight exponent | 0.75 |
| Train/validation/test split | 80/10/10 |

## 6. Evaluation

The model is evaluated using accuracy, macro-F1, per-class recall, and confusion matrices.

The selected model achieved the following test results:

- Accuracy: 81.16%
- Macro-F1: 0.4531
- No Diabetes recall: 87.05%
- Prediabetes recall: 0.00%
- Diabetes recall: 56.20%

Results may vary between training runs.

## 7. Reference

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data.I 
