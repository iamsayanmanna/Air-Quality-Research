# 🌍 When Air Quality Models Fail

### Robustness of Machine Learning Predictions During Extreme Pollution Events in Indian Cities

\<p align="center">
&#x20; \<strong>Can machine learning models remain reliable when air pollution reaches extreme levels?\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Research-Air%20Quality-0D9488?style=for-the-badge](https://img.shields.io/badge/Research-Air%20Quality-0D9488?style=for-the-badge)" alt="Air Quality Research" />
&#x20; \<img src="[https://img.shields.io/badge/Machine%20Learning-Model%20Evaluation-2563EB?style=for-the-badge](https://img.shields.io/badge/Machine%20Learning-Model%20Evaluation-2563EB?style=for-the-badge)" alt="Machine Learning" />
&#x20; \<img src="[https://img.shields.io/badge/Deep%20Learning-Neural%20Networks-7C3AED?style=for-the-badge](https://img.shields.io/badge/Deep%20Learning-Neural%20Networks-7C3AED?style=for-the-badge)" alt="Deep Learning" />
&#x20; \<img src="[https://img.shields.io/badge/Study%20Period-2022--2025-0891B2?style=for-the-badge](https://img.shields.io/badge/Study%20Period-2022--2025-0891B2?style=for-the-badge)" alt="Study Period" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Research%20Project-F59E0B?style=for-the-badge](https://img.shields.io/badge/Status-Research%20Project-F59E0B?style=for-the-badge)" alt="Research Project" />
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-Data%20Science-3776AB?style=flat-square&logo=python&logoColor=white](https://img.shields.io/badge/Python-Data%20Science-3776AB?style=flat-square\&logo=python\&logoColor=white)" alt="Python" />
&#x20; \<img src="[https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square\&logo=pandas)" alt="Pandas" />
&#x20; \<img src="[https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square\&logo=scikitlearn\&logoColor=white)" alt="Scikit-learn" />
&#x20; \<img src="[https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=flat-square&logo=tensorflow&logoColor=white](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=flat-square\&logo=tensorflow\&logoColor=white)" alt="TensorFlow" />
&#x20; \<img src="[https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square\&logo=jupyter\&logoColor=white)" alt="Jupyter" />
\</p>

---

## 📌 Overview

Air pollution prediction is an important application of data science, but a model that performs well under ordinary conditions may not perform equally well during extreme pollution episodes.

This research investigates the **robustness and reliability of Machine Learning (ML) and Deep Learning (DL) models during extreme air pollution events in Indian cities**.

Using historical air-quality data, the project explores pollution patterns, develops predictive models, evaluates their performance on chronological test data, and examines how prediction errors behave under extreme pollution conditions.

Rather than evaluating models only through aggregate performance metrics, this study places particular emphasis on their ability to handle high-pollution observations.

> **Core Research Question:** Do air-quality prediction models remain reliable during extreme pollution episodes, or does their predictive performance deteriorate when accurate predictions matter most?

## 🎯 Research Objectives

- Perform Exploratory Data Analysis (EDA) to understand air-quality patterns, distributions, and extreme observations.
- Develop Machine Learning models for air-quality prediction.
- Implement and evaluate Deep Learning architectures for sequence-based prediction.
- Evaluate predictive performance using appropriate regression metrics.
- Investigate model behaviour during extreme pollution episodes.
- Compare overall test performance with performance on extreme-pollution observations.
- Examine prediction errors, degradation patterns, and model limitations.

## 🔬 Research Design & Methodology

The research follows a structured, time-aware experimental workflow.

| Stage | Research Activity         | Description                                                                            |
| ----- | ------------------------- | -------------------------------------------------------------------------------------- |
| 01    | Exploratory Data Analysis | Investigate data quality, distributions, temporal patterns, and variable relationships |
| 02    | Data Preparation          | Define the target, prepare features, handle missing values, encode and scale data      |
| 03    | Temporal Evaluation       | Preserve chronological ordering during training and testing                            |
| 04    | Model Development         | Develop Machine Learning and Deep Learning models                                      |
| 05    | Overall Evaluation        | Evaluate predictions on the held-out test data                                         |
| 06    | Extreme-Event Evaluation  | Examine model performance for observations meeting the extreme-pollution threshold     |
| 07    | Comparative Analysis      | Compare overall performance, extreme-event errors, and error degradation               |

The analysis distinguishes between general predictive performance and performance on a specifically defined extreme-pollution subset.

## 📂 Repository Structure

```text
Air-Quality-Research/
│
├── notebooks/
│   ├── 01_EDA_Air_Quality.ipynb
│   ├── 02_Machine_Learning_Air_Quality.ipynb
│   ├── 03_Deep_Learning_Air_Quality.ipynb
│   └── 04_ML_vs_DL_Comparison.ipynb
│
├── .gitignore
├── LICENSE
└── README.md
```

**Local research files:** The original dataset, generated graphs, and experiment outputs are maintained locally where applicable. They are not necessarily included in the public GitHub repository.

## 📓 Research Notebooks

The research is organised into four Jupyter notebooks.

| Notebook                                                                 | Research Stage | Description                                                                         |
| ------------------------------------------------------------------------ | -------------- | ----------------------------------------------------------------------------------- |
| [01 — Exploratory Data Analysis](notebooks/01_EDA_Air_Quality.ipynb)     | EDA            | Data exploration, quality checks, statistical summaries, and visual analysis        |
| [02 — Machine Learning](notebooks/02_Machine_Learning_Air_Quality.ipynb) | ML             | Machine Learning experiments, prediction, and model evaluation                      |
| [03 — Deep Learning](notebooks/03_Deep_Learning_Air_Quality.ipynb)       | DL             | MLP, RNN, GRU, and Transformer experiments, robustness analysis, and visualizations |
| [04 — ML vs DL Comparison](notebooks/04_ML_vs_DL_Comparison.ipynb)       | Comparison     | Comparative evaluation of Machine Learning and Deep Learning approaches             |

**Recommended execution order:** 01 → 02 → 03 → 04.

Open the notebooks to explore the implementation, analytical workflow, experiments, and recorded outputs.

## 📊 Dataset

### Dataset Source

The research uses the publicly available Kaggle dataset:

**Air Quality Dataset — Indian Cities (2022–2025)**

\<p align="center">
&#x20; \<a href="[https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025)">
&#x20;   \<img src="[https://img.shields.io/badge/Explore%20Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white](https://img.shields.io/badge/Explore%20Dataset-Kaggle-20BEFF?style=for-the-badge\&logo=kaggle\&logoColor=white)" alt="Explore Dataset on Kaggle" />
&#x20; \</a>
\</p>

- **Dataset Author:** Bhautik Vekariya
- **Platform:** Kaggle
- **Study Period:** 2022–2025
- **Geographic Coverage:** 29 Indian cities
- **Prediction Target:** `US_AQI`
- **Data Format:** CSV

**Dataset Links**

- [Kaggle Dataset — Data & Files](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025/data)
- [Related Kaggle Discussion](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025/discussion/688586)

### Dataset Characteristics

The local research dataset used in the experiments is named:

`INDIA_AQI_COMPLETE_20251126.csv`

| Attribute                | Value                  |
| ------------------------ | ---------------------- |
| Approximate observations | 842,160 rows           |
| Number of columns        | 71                     |
| Geographic coverage      | 29 Indian cities       |
| Study period             | 2022–2025              |
| Target variable          | `US_AQI`               |
| Local CSV size           | Approximately 282.6 MB |

*Dataset statistics refer to the local working dataset used in this research.*

### Target Variable

The primary prediction target is:

`US_AQI`

The research treats this variable as a numerical prediction target and evaluates model behaviour across different air-quality conditions.

### Extreme Pollution Thresholds

The study uses the following operational thresholds for its analysis:

| Analytical Category           | AQI Condition   |
| ----------------------------- | --------------- |
| High Pollution                | `US_AQI >= 201` |
| Very High / Extreme Pollution | `US_AQI > 500`  |

These thresholds define the research analysis groups and should not be interpreted as a complete regulatory classification.

### Dataset Availability

The original CSV file is **not included in this GitHub repository** because of its large local file size.

To obtain the dataset:

1. Open the original [Kaggle dataset page](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025).
2. Download the dataset using your Kaggle account.
3. Extract the downloaded files.
4. Locate the CSV file used in the research.
5. Configure the corresponding local dataset path in the notebooks.

Expected local path:

```text
dataset/
└── INDIA_AQI_COMPLETE_20251126.csv
```

**Data attribution:** The original dataset belongs to its respective publisher. Please refer to the Kaggle dataset page for its original documentation, attribution requirements, and applicable licensing terms.

## ⚙️ Experimental Setup

The Deep Learning experiments use a common training configuration to support a controlled comparison of four neural-network architectures.

| Component                          | Configuration             |
| ---------------------------------- | ------------------------- |
| Prediction target                  | `US_AQI`                  |
| Extreme-pollution threshold        | `US_AQI >= 201`           |
| Geographic coverage                | 29 Indian cities          |
| Study period                       | 2022–2025                 |
| Training / testing split           | Chronological 80% / 20%   |
| Time-series lookback window        | 24 time steps             |
| Deep Learning input features       | 14                        |
| Parameters per Deep Learning model | 76,601                    |
| Maximum training epochs            | 20                        |
| Batch size                         | 512                       |
| Validation split                   | 10% of training sequences |
| Early stopping patience            | 5 epochs                  |
| Optimizer                          | Adam                      |
| Learning rate                      | 0.001                     |
| Loss function                      | Mean Squared Error (MSE)  |
| Random seed                        | 42                        |

### Deep Learning Architectures

Four neural-network architectures are evaluated:

| Model       | Architecture                    |
| ----------- | ------------------------------- |
| MLP         | Multi-Layer Perceptron          |
| RNN         | Simple Recurrent Neural Network |
| GRU         | Gated Recurrent Unit            |
| Transformer | Attention-based sequence model  |

All four architectures are configured with the same total parameter count of **76,601 parameters**.

Equal parameter counts provide a controlled comparison of model size. However, they do not imply identical computational costs, inductive biases, or effective learning capacity.

## 📏 Evaluation Metrics

The research evaluates regression performance using the following metrics:

| Metric | Full Name                    | Purpose                                                           |
| ------ | ---------------------------- | ----------------------------------------------------------------- |
| MAE    | Mean Absolute Error          | Measures average absolute prediction error                        |
| RMSE   | Root Mean Squared Error      | Penalises larger prediction errors more strongly                  |
| R²     | Coefficient of Determination | Measures predictive performance relative to a mean-based baseline |

Metrics are examined separately for:

- The complete chronological test set.
- The extreme-pollution subset, defined by `US_AQI >= 201`.
- Observations above `US_AQI > 500` for additional error analysis.

Negative R² values indicate performance worse than a mean-based prediction baseline on the evaluated sample.

## 🧠 Model Comparison & Robustness Analysis

An important component of this research is the comparison between overall model performance and performance under extreme pollution conditions.

The analysis considers:

- Overall MAE, RMSE, and R².
- Extreme-subset MAE, RMSE, and R².
- Changes in prediction errors across evaluation subsets.
- Error degradation factors.
- Overprediction and underprediction behaviour.
- City-wise distribution of observations above `US_AQI > 500`.

The four Deep Learning architectures are evaluated using a common parameter budget, while the comparative notebook brings the ML and DL experiments together.

**Interpretation principle:** A lower overall error does not automatically establish greater reliability during extreme pollution events. Extreme-subset sample size, target distribution, and error behaviour must also be considered.

Detailed experimental results are documented in the corresponding research notebooks.

## 🌫️ Why Extreme Pollution Matters

Extreme pollution observations may represent a relatively small portion of the complete dataset, but they are central to the research question.

A model can perform well on the majority of observations while producing substantial errors on unusually high AQI values.

This creates an important distinction between:

- **Average predictive performance** — how well the model performs across the complete test dataset.
- **Extreme-event performance** — how well the model handles the observations that represent the primary research focus.

By examining both, the project aims to provide a more meaningful assessment of predictive reliability in environmental data science.

## 🛠️ Technology Stack

| Category                | Technologies        |
| ----------------------- | ------------------- |
| Programming Language    | Python              |
| Data Manipulation       | Pandas, NumPy       |
| Data Visualization      | Matplotlib, Seaborn |
| Machine Learning        | Scikit-learn        |
| Deep Learning           | TensorFlow / Keras  |
| Development Environment | Jupyter Notebook    |
| Version Control         | Git, GitHub         |
| Dataset Hosting         | Kaggle              |

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Access to the original Kaggle dataset
- A compatible environment for the required data-science libraries

### 1. Clone the Repository

```bash
git clone https://github.com/iamsayanmanna/Air-Quality-Research.git
```

```bash
cd Air-Quality-Research
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```cmd
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter tensorflow
```

### 4. Download the Dataset

Download the original dataset from:

[Air Quality Dataset — Indian Cities (2022–2025)](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025)

Place the CSV file in the expected local dataset directory and update the notebook path if necessary.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the `notebooks/` directory and execute the notebooks in the recommended order.

> **Reproducibility note:** Package versions, dataset paths, and notebook execution settings can affect experimental results. The repository does not currently provide a pinned environment specification. Configure a compatible environment before reproducing the experiments.

## ⚠️ Limitations & Responsible Interpretation

- Experimental findings depend on dataset quality, preprocessing, feature selection, and model configuration.
- A chronological holdout does not automatically establish generalisation to entirely unseen cities or future pollution regimes.
- Extreme-pollution observations represent a smaller subset of the test data, so their metrics should be interpreted with sample size in mind.
- Equal parameter counts do not guarantee equal computational cost or equivalent model capacity.
- Overall and extreme-subset metrics describe different evaluation distributions and should be compared carefully.
- Predictive performance alone does not establish causal relationships between pollutants, weather conditions, and air quality.
- These experiments are research analyses, not a substitute for official air-quality monitoring or public-health guidance.

## 🔭 Future Research Directions

Potential extensions of this research include:

- City-wise and seasonal model robustness evaluation.
- Analysis of individual extreme pollution episodes.
- Investigation of prediction uncertainty and calibration.
- Alternative temporal validation strategies.
- Generalisation testing across unseen cities.
- Additional model baselines and systematic hyperparameter optimisation.
- Versioned experiment configurations and fully reproducible dependency management.

## 👨‍💻 Author

**Sayan Manna**

BCA Student | Data Analytics | Machine Learning | Deep Learning | Web Development

\<p>   \<a href="[https://github.com/iamsayanmanna](https://github.com/iamsayanmanna)">     \<img src="[https://img.shields.io/badge/GitHub-@iamsayanmanna-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-@iamsayanmanna-181717?style=for-the-badge\&logo=github\&logoColor=white)" alt="GitHub Profile" />   \</a>   \<a href="[https://www.linkedin.com/in/iamsayanmanna/](https://www.linkedin.com/in/iamsayanmanna/)">     \<img src="[https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge\&logo=linkedin\&logoColor=white)" alt="LinkedIn Profile" />   \</a> \</p>

**Research Repository:**
[https://github.com/iamsayanmanna/Air-Quality-Research](https://github.com/iamsayanmanna/Air-Quality-Research)

## 📚 Dataset Attribution

The dataset used in this research is credited to its original publisher:

**Bhautik Vekariya** — *Air Quality Dataset: Indian Cities (2022–2025)*

[Kaggle Dataset Page](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025)

Please refer to the original Kaggle page for dataset documentation, attribution, and licensing information.

The research implementation, analytical workflow, and model experiments presented in this repository are maintained separately from the original dataset.

---

\<p align="center">   \<strong>Understanding when predictive models fail is as important as understanding when they succeed.\</strong> \</p>

\<p align="center">   \<sub>Research • Experimentation • Robustness • Environmental Data Science\</sub> \</p>
