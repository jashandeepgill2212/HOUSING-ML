"""
utils.py — Shared helper functions for the Housing ML project
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TIER_ORDER  = ['Budget', 'Mid-range', 'Premium', 'Luxury']
TIER_COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
THRESHOLDS  = [700_000, 1_100_000, 1_500_000]

FEATURES = [
    'Avg. Area Income',
    'Avg. Area House Age',
    'Avg. Area Number of Rooms',
    'Avg. Area Number of Bedrooms',
    'Area Population',
]


def assign_tier(price: float) -> str:
    """Map a raw price value to a tier label."""
    if price < THRESHOLDS[0]:
        return 'Budget'
    elif price < THRESHOLDS[1]:
        return 'Mid-range'
    elif price < THRESHOLDS[2]:
        return 'Premium'
    return 'Luxury'


def load_data(path: str = 'data/housing.csv') -> pd.DataFrame:
    """Load the housing CSV and add the Price_Tier column."""
    df = pd.read_csv(path)
    df['Price_Tier'] = df['Price'].apply(assign_tier)
    return df


def regression_metrics(y_true, y_pred) -> dict:
    """Return a dict of MAE, RMSE, and R² for regression evaluation."""
    return {
        'MAE':  mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R²':   r2_score(y_true, y_pred),
    }


def print_regression_metrics(name: str, y_true, y_pred) -> None:
    m = regression_metrics(y_true, y_pred)
    print(f"{name:25s}  MAE=${m['MAE']:>10,.0f}  "
          f"RMSE=${m['RMSE']:>10,.0f}  R²={m['R²']:.4f}")


def format_price(value: float) -> str:
    """Return a human-readable price string."""
    if value >= 1_000_000:
        return f'${value/1_000_000:.2f}M'
    return f'${value:,.0f}'


def plot_predicted_vs_actual(y_true, y_pred, title: str = 'Predicted vs Actual') -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    mn, mx = min(y_true), max(y_true)
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color='#2196F3')
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
    ax.set_xlabel('Actual Price')
    ax.set_ylabel('Predicted Price')
    ax.set_title(title, fontweight='bold')
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
    ax.legend()
    plt.tight_layout()
    plt.show()
