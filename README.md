# Hierarchical Personal Color Classification Using CNN and Transfer Learning

## Overview

This repository contains the implementation of a hierarchical deep learning approach for personal color classification using facial images from the Armocromia 12-Season Dataset.

The classification process consists of two stages:

1. **Main Season Classification:** Classifying images into four main seasonal categories: Autumn, Spring, Summer, and Winter.
2. **Subcategory Classification:** Classifying each season into three subcategories, resulting in 12 personal color categories.

The experiments evaluate different CNN architectures, fine-tuning strategies, specialist models, and routing methods.

## Dataset

This study uses the **Armocromia 12-Season Dataset**, available on Hugging Face.

**Dataset source:**  
https://huggingface.co/datasets/menes000/armocromia-12-season

The dataset contains facial images categorized into 12 personal color subcategories across four main seasons.

The original dataset is not included in this repository. Users can access the dataset through the link above.

## Methodology

### 1. Data Preprocessing

The preprocessing steps include:

- Loading images from a ZIP file.
- Checking image quality and class distribution.
- Identifying duplicate images using SHA-256 hashing.
- Resizing images to 224 × 224 pixels.
- Splitting the data into training, validation, and test sets.
- Applying data augmentation, including random horizontal flipping and rotation.

### 2. Main Classification Models

Four CNN architectures were evaluated:

- CNN from Scratch
- MobileNetV2
- EfficientNetB0
- ResNet50

The model selection was based primarily on validation Macro F1-score. Fine-tuning was also performed on the selected main classification model.

### 3. Specialist Models

Four specialist models were developed to classify the three subcategories within each main season.

Two specialist training strategies were evaluated:

- **V1:** Checkpoint selection based on validation loss.
- **V2:** Checkpoint selection based on validation Macro F1-score.

### 4. Routing Strategies

The following routing strategies were evaluated:

- Hard Routing
- Soft Routing
- Top-2 Routing
- Power-Weighted Top-2 Fusion

Oracle specialist evaluation was also performed to examine the effect of season classification errors on the hierarchical classification process.

## Evaluation Metrics

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

Macro F1-score was used as the primary metric for model selection.

## Experimental Results

The best validation Macro F1-score obtained through fusion optimization was **0.3108**.

The final test performance on the 12 subcategories was:

| Metric | Test Result |
|---|---:|
| Accuracy | 0.2522 |
| Macro F1-score | 0.2223 |

These results indicate that distinguishing between the 12 personal color subcategories remains challenging for the proposed hierarchical classification approach.

## Repository Contents

```text
├── README.md
├── requirements.txt
└── 0036_0037_0071_Syntax_UAS_ADI.ipynb
```

The Jupyter Notebook contains the complete experimental workflow, from data preprocessing and model training to routing experiments and final evaluation.

## Requirements

The implementation uses Python, TensorFlow, Keras, and other supporting libraries.

Install the required libraries using:

```bash
pip install -r requirements.txt
```

## How to Run

The notebook is designed to run in Google Colab.

1. Clone or download this repository.
2. Open the notebook in Google Colab.
3. Download the dataset from the Hugging Face source.
4. Prepare the dataset as a ZIP file containing the image folders for the 12 classes.
5. Run the notebook cells sequentially.
6. Upload the dataset ZIP file when prompted.
7. Run the experiments and evaluation sections.
8. Download the generated experimental results from the notebook.

## Output

The notebook automatically saves experimental outputs in the `hasil_eksperimen_keras` directory, including:

- Model comparison results.
- Specialist evaluation results.
- Routing and fusion comparison results.
- Classification reports.
- Final test predictions.
- Model configurations and trained model files.

The generated output can also be downloaded as a ZIP file.

## References

1. Hugging Face. *Armocromia 12-Season Dataset*. https://huggingface.co/datasets/menes000/armocromia-12-season
2. Stacchio, L., Paolanti, M., Spigarelli, F., & Frontoni, E. (2025). Deep Armocromia: A novel dataset for face seasonal color analysis and classification. *Computer Vision – ECCV 2024 Workshops*. https://doi.org/10.1007/978-3-031-91569-7_22
3. Sandler, M., et al. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*. https://doi.org/10.1109/CVPR.2018.00474
4. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*. https://proceedings.mlr.press/v97/tan19a.html
5. He, K., et al. (2016). Deep residual learning for image recognition. *CVPR*. https://doi.org/10.1109/CVPR.2016.90
