"""
train.py — Train regression and classification models on the housing dataset.

Usage:
    python src/train.py
    python src/train.py --data data/housing.csv --output outputs/
"""

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor,
                              RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from utils import (FEATURES, TIER_COLORS, TIER_ORDER, assign_tier,
                   load_data, print_regression_metrics, regression_metrics)

warnings.filterwarnings('ignore')
SEED = 42


# ──────────────────────────────────────────────
# 1. Data
# ──────────────────────────────────────────────
def prepare_data(data_path: str):
    df = load_data(data_path)
    print(f"Loaded {len(df):,} rows from '{data_path}'")
    print(f"Tier distribution:\n{df['Price_Tier'].value_counts().to_string()}\n")

    X = df[FEATURES]
    y_reg = df['Price']
    y_clf = df['Price_Tier']

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf,
        test_size=0.2, random_state=SEED, stratify=y_clf
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")
    return X_train_s, X_test_s, yr_train, yr_test, yc_train, yc_test, scaler


# ──────────────────────────────────────────────
# 2. Regression
# ──────────────────────────────────────────────
def train_regression(X_train, X_test, yr_train, yr_test, output_dir: str):
    print("=" * 55)
    print("  REGRESSION")
    print("=" * 55)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge':             Ridge(alpha=10),
        'Lasso':             Lasso(alpha=100),
        'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=SEED),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=SEED),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, yr_train)
        preds = model.predict(X_test)
        results[name] = {**regression_metrics(yr_test, preds), 'preds': preds, 'model': model}
        print_regression_metrics(name, yr_test, preds)

    best_name = max(results, key=lambda n: results[n]['R²'])
    print(f"\n✅ Best regressor: {best_name}  (R²={results[best_name]['R²']:.4f})")

    # Save best model
    best_path = os.path.join(output_dir, 'best_regressor.pkl')
    with open(best_path, 'wb') as f:
        pickle.dump(results[best_name]['model'], f)
    print(f"   Saved → {best_path}")

    # Plot: model comparison
    names  = list(results.keys())
    r2s    = [results[n]['R²']   for n in names]
    maes   = [results[n]['MAE']  for n in names]
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, vals, title, fmt in zip(
        axes, [r2s, maes], ['R² Score', 'MAE ($)'], ['', '$']
    ):
        bars = ax.barh(names, vals, color=colors, edgecolor='white')
        ax.set_title(title, fontweight='bold')
        for bar, v in zip(bars, vals):
            label = f'{fmt}{v:,.0f}' if fmt == '$' else f'{v:.4f}'
            ax.text(v * 0.98, bar.get_y() + bar.get_height() / 2,
                    label, va='center', ha='right', fontsize=9,
                    color='white', fontweight='bold')

    plt.suptitle('Regression Model Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'regression_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Plot saved → {output_dir}/regression_comparison.png\n")

    return results, best_name


# ──────────────────────────────────────────────
# 3. Classification
# ──────────────────────────────────────────────
def train_classification(X_train, X_test, yc_train, yc_test, output_dir: str):
    print("=" * 55)
    print("  CLASSIFICATION")
    print("=" * 55)

    models = {
        'KNN (k=7)':         KNeighborsClassifier(n_neighbors=7),
        'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=SEED),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, yc_train)
        preds = model.predict(X_test)
        acc   = accuracy_score(yc_test, preds)
        results[name] = {'acc': acc, 'preds': preds, 'model': model}
        print(f"{name:25s}  Accuracy: {acc:.4f}")

    best_name = max(results, key=lambda n: results[n]['acc'])
    print(f"\n✅ Best classifier: {best_name}  (Acc={results[best_name]['acc']:.4f})")
    print(f"\n{classification_report(yc_test, results[best_name]['preds'], target_names=TIER_ORDER)}")

    # Save best model
    best_path = os.path.join(output_dir, 'best_classifier.pkl')
    with open(best_path, 'wb') as f:
        pickle.dump(results[best_name]['model'], f)
    print(f"   Saved → {best_path}")

    # Plot: confusion matrices
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm   = confusion_matrix(yc_test, res['preds'], labels=TIER_ORDER)
        disp = ConfusionMatrixDisplay(cm, display_labels=TIER_ORDER)
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(f'{name}\nAcc={res["acc"]:.3f}')
        ax.tick_params(axis='x', rotation=30)

    plt.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'classification_confusion.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Plot saved → {output_dir}/classification_confusion.png\n")

    return results, best_name


# ──────────────────────────────────────────────
# 4. Cross-Validation
# ──────────────────────────────────────────────
def run_cross_validation(X_train, yr_train, yc_train):
    print("=" * 55)
    print("  5-FOLD CROSS-VALIDATION")
    print("=" * 55)

    cv_models_reg = {
        'Linear Regression': LinearRegression(),
        'Random Forest':     RandomForestRegressor(n_estimators=50, random_state=SEED),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=50, random_state=SEED),
    }
    cv_models_clf = {
        'KNN':               KNeighborsClassifier(n_neighbors=7),
        'Random Forest':     RandomForestClassifier(n_estimators=50, random_state=SEED),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=SEED),
    }

    print("\nRegression (R²):")
    for name, model in cv_models_reg.items():
        scores = cross_val_score(model, X_train, yr_train, cv=5, scoring='r2')
        print(f"  {name:22s}  Mean={scores.mean():.4f}  Std={scores.std():.4f}")

    print("\nClassification (Accuracy):")
    for name, model in cv_models_clf.items():
        scores = cross_val_score(model, X_train, yc_train, cv=5, scoring='accuracy')
        print(f"  {name:22s}  Mean={scores.mean():.4f}  Std={scores.std():.4f}")
    print()


# ──────────────────────────────────────────────
# 5. Save scaler
# ──────────────────────────────────────────────
def save_scaler(scaler, output_dir: str):
    path = os.path.join(output_dir, 'scaler.pkl')
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved → {path}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Train Housing ML models')
    parser.add_argument('--data',   default='data/housing.csv', help='Path to CSV')
    parser.add_argument('--output', default='outputs/',         help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    X_train, X_test, yr_train, yr_test, yc_train, yc_test, scaler = prepare_data(args.data)
    train_regression(X_train, X_test, yr_train, yr_test, args.output)
    train_classification(X_train, X_test, yc_train, yc_test, args.output)
    run_cross_validation(X_train, yr_train, yc_train)
    save_scaler(scaler, args.output)

    print("\n🎉 Training complete. All outputs saved to:", args.output)


if __name__ == '__main__':
    main()
