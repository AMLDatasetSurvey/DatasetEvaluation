import os

import numpy as np
import pandas
from sklearn.metrics import roc_auc_score
from src.experiments.datasets import BerkaPlusInfo, RaboPlusInfo, get_datasets_info

DATASET_STATS_RESULTS_DIR = './results/dataset_stats/'
RESULTS_DIR = './results/auc_per_feature/'

FEATURES = ['in_degree', 'out_degree', 'unique_in_degree', 'unique_out_degree', 'in_strength', 'out_strength']

UNLABELED_DATASETS = {RaboPlusInfo.name, BerkaPlusInfo.name}


def auc(x, y):
    score = roc_auc_score(y, x)
    return max(score, 1 - score)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []
    for dataset_info in get_datasets_info():
        if dataset_info.name in UNLABELED_DATASETS:
            continue

        df = pandas.read_csv(DATASET_STATS_RESULTS_DIR + dataset_info.name + '_stats.csv')
        y = df['is_ml'].values.astype(bool)
        X = df[FEATURES].values
        ml_prevalence = y.mean()

        print(f'\n{dataset_info.name}  (ML prevalence: {ml_prevalence:.2%})')

        for i, feature in enumerate(FEATURES):
            score = auc(X[:, i], y)
            rows.append({'dataset': dataset_info.name, 'feature': feature, 'auc': round(score, 4)})
            print(f'  {feature}: AUC={score:.4f}')

    results = pandas.DataFrame(rows)
    output_path = RESULTS_DIR + 'auc_per_feature.csv'
    results.to_csv(output_path, index=False)
    print(f'\nResults saved to {output_path}')


if __name__ == '__main__':
    main()
