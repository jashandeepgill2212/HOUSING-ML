# 🏠 Housing Price — Regression & Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A complete end-to-end machine learning project on US housing data covering **regression** (predict exact price) and **classification** (predict price tier), with EDA, feature engineering, model comparison, cross-validation, and a live predictor.

---

## 📁 Project Structure

```
housing-ml-project/
├── data/
│   └── housing.csv              # Raw dataset (5,000 records)
├── notebooks/
│   └── housing_ml.ipynb         # Full Jupyter notebook
├── src/
│   ├── train.py                 # Model training script
│   ├── predict.py               # Live predictor CLI
│   └── utils.py                 # Helper functions
├── outputs/
│   └── .gitkeep                 # Model outputs & plots saved here
├── docs/
│   └── results.md               # Model results summary
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

| Feature | Description |
|---|---|
| `Avg. Area Income` | Average income of residents in the area |
| `Avg. Area House Age` | Average age of houses in the area (years) |
| `Avg. Area Number of Rooms` | Average number of rooms per house |
| `Avg. Area Number of Bedrooms` | Average number of bedrooms per house |
| `Area Population` | Population of the area |
| `Price` | **Target** — House sale price ($) |

**5,000 records · No missing values · US housing market**

---

## 🎯 Tasks

### Regression — Predict Price
Models trained: **Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting**

### Classification — Predict Price Tier
| Tier | Price Range |
|---|---|
| Budget | < $700,000 |
| Mid-range | $700k – $1.1M |
| Premium | $1.1M – $1.5M |
| Luxury | > $1.5M |

Models trained: **KNN, Random Forest, Gradient Boosting**

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/housing-ml-project.git
cd housing-ml-project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/housing_ml.ipynb
```

### 4. Or run the training script
```bash
python src/train.py
```

### 5. Make a prediction
```bash
python src/predict.py --income 79000 --age 5.5 --rooms 7 --bedrooms 4 --population 35000
```

---

## 📈 Results

| Model | Task | R² / Accuracy |
|---|---|---|
| Linear Regression | Regression | ~0.918 |
| Ridge | Regression | ~0.918 |
| Lasso | Regression | ~0.917 |
| Random Forest | Regression | **~0.985** |
| Gradient Boosting | Regression | ~0.978 |
| KNN | Classification | ~0.88 |
| Random Forest | Classification | **~0.97** |
| Gradient Boosting | Classification | ~0.96 |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **pandas** — data manipulation
- **numpy** — numerical computing
- **matplotlib / seaborn** — visualization
- **scikit-learn** — ML models, preprocessing, evaluation

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

> Built with ❤️ using scikit-learn and Python
