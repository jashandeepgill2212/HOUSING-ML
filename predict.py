"""
predict.py — Live predictor CLI using saved models.

Usage:
    python src/predict.py --income 79000 --age 5.5 --rooms 7 --bedrooms 4 --population 35000

    # Or use defaults (dataset mean values):
    python src/predict.py
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

from utils import FEATURES, TIER_ORDER, format_price


def load_artifact(path: str, name: str):
    if not os.path.exists(path):
        print(f"❌ {name} not found at '{path}'. Run `python src/train.py` first.")
        sys.exit(1)
    with open(path, 'rb') as f:
        return pickle.load(f)


def predict(income, age, rooms, bedrooms, population,
            output_dir: str = 'outputs/'):

    scaler    = load_artifact(os.path.join(output_dir, 'scaler.pkl'),         'Scaler')
    regressor = load_artifact(os.path.join(output_dir, 'best_regressor.pkl'), 'Regressor')
    classifier = load_artifact(os.path.join(output_dir, 'best_classifier.pkl'), 'Classifier')

    sample = pd.DataFrame([{
        'Avg. Area Income':             income,
        'Avg. Area House Age':          age,
        'Avg. Area Number of Rooms':    rooms,
        'Avg. Area Number of Bedrooms': bedrooms,
        'Area Population':              population,
    }])

    sample_s = scaler.transform(sample)

    pred_price = regressor.predict(sample_s)[0]
    pred_tier  = classifier.predict(sample_s)[0]
    tier_proba = classifier.predict_proba(sample_s)[0]
    proba_dict = dict(zip(classifier.classes_, tier_proba))

    print()
    print("━" * 52)
    print("        🏠  HOUSING PRICE PREDICTION")
    print("━" * 52)
    print(f"  Input Values:")
    print(f"    Area Income     :  ${income:>12,.0f}")
    print(f"    House Age       :  {age:.1f} years")
    print(f"    Rooms           :  {rooms:.1f}")
    print(f"    Bedrooms        :  {bedrooms:.1f}")
    print(f"    Population      :  {population:>12,.0f}")
    print()
    print(f"  Predicted Price   :  {format_price(pred_price)}")
    print(f"  Predicted Tier    :  {pred_tier}")
    print()
    print("  Tier Probabilities:")
    for tier in TIER_ORDER:
        p   = proba_dict.get(tier, 0.0)
        bar = '█' * int(p * 35)
        print(f"    {tier:12s}  {bar:<35s} {p*100:.1f}%")
    print("━" * 52)
    print()


def main():
    parser = argparse.ArgumentParser(description='Housing Price Predictor')
    parser.add_argument('--income',     type=float, default=79000,  help='Avg. area income ($)')
    parser.add_argument('--age',        type=float, default=5.5,    help='Avg. house age (years)')
    parser.add_argument('--rooms',      type=float, default=7.0,    help='Avg. number of rooms')
    parser.add_argument('--bedrooms',   type=float, default=4.0,    help='Avg. number of bedrooms')
    parser.add_argument('--population', type=float, default=35000,  help='Area population')
    parser.add_argument('--output',     type=str,   default='outputs/', help='Directory with saved models')
    args = parser.parse_args()

    predict(
        income=args.income,
        age=args.age,
        rooms=args.rooms,
        bedrooms=args.bedrooms,
        population=args.population,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()
