# When Air Quality Models Fail

### Robustness of Machine Learning Predictions During Extreme Pollution Events in Indian Cities

## Research Overview

This research investigates the robustness of machine learning and deep learning models for predicting air quality in Indian cities, with particular attention to extreme pollution events.

The study examines model performance under normal and extreme pollution conditions and compares traditional machine learning approaches with deep learning architectures.

## Dataset

- Dataset: Indian Air Quality Dataset
- Target variable: `US_AQI`
- Study period: 2022–2025
- Coverage: 29 Indian cities
- Extreme pollution threshold: `US_AQI >= 201`
- Very high pollution threshold: `US_AQI > 500`

The original dataset is maintained locally and is not included in this repository.

## Repository Structure

```text
Air-Quality-Research/
├── notebooks/
│   ├── 01_EDA_Air_Quality.ipynb
│   ├── 02_Machine_Learning_Air_Quality.ipynb
│   ├── 03_Deep_Learning_Air_Quality.ipynb
│   └── 04_ML_vs_DL_Comparison.ipynb
├── .gitignore
├── LICENSE
└── README.md
```

## Research Workflow

1. Exploratory Data Analysis (EDA)
2. Machine Learning Model Development
3. Deep Learning Model Development
4. Machine Learning vs Deep Learning Comparison
5. Extreme Pollution Event Analysis

## Models

The notebooks cover machine learning and deep learning approaches, including MLP, RNN, GRU and Transformer architectures.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TensorFlow / Keras
- Jupyter Notebook

## Reproducibility

The notebooks contain the analysis and model development workflow. The original dataset is not publicly included, so execution requires access to the corresponding local dataset and the dependencies used in the notebooks.

## License

See the [LICENSE](LICENSE) file for details.