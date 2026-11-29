# COVID-19 Detection from CT Images Using Transfer Learning & Time-Series Forecasting

A Python-based deep learning project combining **medical image classification** and **epidemiological time-series forecasting** to explore two aspects of COVID-19 analysis.

The project consists of two main components:

1. **COVID-19 CT Image Classification:** A transfer-learning pipeline using pretrained convolutional neural networks (CNNs) to distinguish between COVID-19 and normal CT scan images.
2. **COVID-19 Time-Series Forecasting:** A forecasting model using Facebook Prophet to analyse historical COVID-19 confirmed cases in Syria and predict short-term trends.

The project explores the application of computer vision, deep learning and predictive analytics in healthcare-related data analysis.

## Project Overview

### 1. COVID-19 Detection from CT Images

A deep learning pipeline was developed to classify CT scan images into two categories:

- **COVID-19:** CT images associated with COVID-19 cases.
- **Normal:** CT images without COVID-19.

The workflow includes:

- Loading and organising CT image datasets.
- Extracting image paths and assigning binary class labels.
- Resizing images to 128 × 128 pixels.
- Normalising pixel values.
- Splitting the dataset into training and testing sets.
- Applying transfer learning with pretrained CNN architectures.
- Training and evaluating classification models.

#### Deep Learning Architectures

The model-building pipeline supports several pretrained architectures:

| Architecture | Description |
|---|---|
| InceptionV3 | CNN architecture using multi-scale feature extraction |
| ResNet50 | Deep residual network |
| VGG16 | Deep convolutional neural network |
| VGG19 | Deeper VGG architecture |
| EfficientNet B0–B7 | Scalable CNN architectures with different model configurations |

The notebook includes an EfficientNetB5 training configuration and an EfficientNetB3 model-loading and evaluation workflow.

#### Model Evaluation

The project includes several evaluation and visualisation methods:

- Accuracy, precision, recall and F1-score.
- Sensitivity and specificity.
- ROC curve and AUC.
- Precision-recall curves.
- Confusion matrix.
- Training and validation accuracy and loss curves.

These metrics provide different perspectives on classification performance, particularly the ability to identify COVID-19 cases and distinguish them from normal cases.

### 2. COVID-19 Time-Series Forecasting

The second component analyses historical COVID-19 statistics and applies **Facebook Prophet** to forecast future confirmed cases.

The epidemiological data is obtained from the Johns Hopkins University CSSE COVID-19 dataset.

The workflow includes:

- Loading global confirmed, recovered and death statistics.
- Extracting historical records for Syria.
- Preparing daily confirmed-case observations.
- Converting dates into the format required by Prophet.
- Training a forecasting model.
- Generating a seven-day forecast.
- Visualising predicted trends and uncertainty intervals.

The Prophet model uses a 90% uncertainty interval to represent the forecast's lower and upper bounds.

### Methodology

The project follows two independent analytical workflows.

**Medical Image Classification**

1. CT image collection and loading.
2. Image preprocessing and normalisation.
3. Binary class labelling.
4. Training/testing split.
5. Transfer learning using pretrained CNNs.
6. Model training and evaluation.
7. Performance visualisation and comparison.

**Time-Series Forecasting**

1. Collection of historical COVID-19 statistics.
2. Extraction of confirmed-case data for Syria.
3. Time-series preparation and date conversion.
4. Prophet model training.
5. Seven-day future forecasting.
6. Forecast visualisation.

## Technologies & Libraries

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, CNNs, Transfer Learning |
| Pretrained Models | InceptionV3, ResNet50, VGG16, VGG19, EfficientNet |
| Machine Learning | Scikit-learn |
| Forecasting | Facebook Prophet |
| Data Processing | NumPy, Pandas |
| Visualisation | Matplotlib, Seaborn, Plotly |

## Dataset Sources

**CT Scan Images**

The notebook uses a locally configured CT dataset organised into two folders:

- `COVID`
- `Non-COVID`

The original notebook references Google Drive paths for accessing the image data. The dataset itself is not included in this repository.

**COVID-19 Epidemiological Data**

Historical confirmed, recovered and death statistics are obtained from:

[Johns Hopkins University CSSE COVID-19 Dataset](https://github.com/CSSEGISandData/COVID-19)

The forecasting experiment focuses on confirmed COVID-19 cases in Syria.

## Repository Structure

```text
COVID-19-CT---X-Ray-Detection-Using-Transfer-Learning--with-Forecasting/
│
├── 1.ipynb
│   └── Main notebook containing image classification
│       and time-series forecasting workflows.
│
└── README.md
    └── Project documentation.
```

## Getting Started

### Requirements

- Python
- Jupyter Notebook or Google Colab
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Facebook Prophet

### Installation

Clone the repository:

```bash
git clone https://github.com/abedallbz/COVID-19-CT---X-Ray-Detection-Using-Transfer-Learning--with-Forecasting-.git
```

Navigate to the project directory:

```bash
cd COVID-19-CT---X-Ray-Detection-Using-Transfer-Learning--with-Forecasting-
```

Install the main dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn opencv-python tensorflow
```

For the EfficientNet implementation used in the original notebook:

```bash
pip install efficientnet
```

For the forecasting component, the original notebook uses the legacy `fbprophet` package. A compatible environment may be required:

```bash
pip install fbprophet
```

### Running the Notebook

Open the notebook using Jupyter:

```bash
jupyter notebook 1.ipynb
```

Alternatively, upload it to Google Colab.

**Important:** The original notebook uses Google Drive paths for CT images, saved datasets, model weights and training history. Update these paths to match your local dataset or Google Drive configuration before running the relevant cells.

A GPU-enabled environment is recommended for deep learning experiments.

## Limitations

- The active image-classification workflow uses CT scan images; X-ray paths are present in the notebook but are not part of the active workflow.
- The CT image dataset must be provided separately.
- The original implementation relies on Google Colab/Google Drive paths and older TensorFlow/Keras and Prophet interfaces.
- The forecasting experiment focuses on confirmed cases in Syria and uses historical data; its predictions should not be interpreted as reliable public-health forecasts without further validation.
- This is an experimental academic project, not a clinically validated diagnostic system.

## Author

**Abdulrahman Bazbouz**

- GitHub: [@abedallbz](https://github.com/abedallbz)
- LinkedIn: [Abdulrahman Bazbouz](https://www.linkedin.com/in/abdulrahman-bazbouz/)

---

*An applied machine learning project exploring transfer learning for medical image classification and time-series forecasting for epidemiological data.*
