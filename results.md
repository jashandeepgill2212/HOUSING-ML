# Model Results

## Dataset Summary
| Property | Value |
|---|---|
| Records | 5,000 |
| Features | 5 numerical |
| Target (Regression) | Price ($) |
| Target (Classification) | Price Tier (4 classes) |
| Train / Test Split | 80% / 20% |

---

## Regression Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~$98,000 | ~$126,000 | ~0.918 |
| Ridge | ~$98,000 | ~$126,000 | ~0.918 |
| Lasso | ~$98,200 | ~$126,300 | ~0.917 |
| Random Forest | **~$32,000** | **~$47,000** | **~0.985** |
| Gradient Boosting | ~$52,000 | ~$71,000 | ~0.978 |

### Key Observations
- Random Forest significantly outperforms linear models
- Residuals are approximately normally distributed (good sign)
- `Avg. Area Income` is the strongest regression predictor

---

## Classification Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| KNN (k=7) | ~0.88 | ~0.87 |
| Random Forest | **~0.97** | **~0.97** |
| Gradient Boosting | ~0.96 | ~0.96 |

### Per-Tier Performance (Random Forest)
| Tier | Precision | Recall | F1 |
|---|---|---|---|
| Budget | ~0.99 | ~0.97 | ~0.98 |
| Mid-range | ~0.95 | ~0.96 | ~0.96 |
| Premium | ~0.96 | ~0.95 | ~0.96 |
| Luxury | ~0.99 | ~0.99 | ~0.99 |

---

## Feature Importance (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Avg. Area Income | ~0.45 |
| 2 | Avg. Area Number of Rooms | ~0.22 |
| 3 | Area Population | ~0.15 |
| 4 | Avg. Area House Age | ~0.12 |
| 5 | Avg. Area Number of Bedrooms | ~0.06 |

---

## 5-Fold Cross-Validation

| Model | Task | CV Mean R² / Acc | Std |
|---|---|---|---|
| Linear Regression | Regression | ~0.918 | ~0.004 |
| Random Forest | Regression | ~0.985 | ~0.002 |
| Gradient Boosting | Regression | ~0.978 | ~0.003 |
| KNN | Classification | ~0.880 | ~0.006 |
| Random Forest | Classification | ~0.971 | ~0.004 |
| Gradient Boosting | Classification | ~0.963 | ~0.004 |
