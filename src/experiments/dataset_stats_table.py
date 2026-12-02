import pandas

from src.experiments.dataset_stats import DATASET_STATS_RESULTS_DIR
from src.experiments.datasets import (
    AML_SIM_1M_NAME, AMLWORLD_NAME, BERKA_PLUS_NAME, RABOBANK_PLUS_NAME, SAMLD_NAME,
)

DATASET_DISPLAY_ORDER = [
    (BERKA_PLUS_NAME, 'Berka', 2191),
    (AML_SIM_1M_NAME, 'AMLSim', 200),
    (AMLWORLD_NAME, 'AMLworld', 97),
    (SAMLD_NAME, 'SAML-D', 382),
    (RABOBANK_PLUS_NAME, 'Rabobank', 4018),
]

FEATURE_ORDER = [
    ('in_degree', 'Nr. credit trans. per account'),
    ('out_degree', 'Nr. debit trans. per account'),
    ('unique_in_degree', 'Nr. distinct credit counterparties per account'),
    ('unique_out_degree', 'Nr. distinct debit counterparties per account'),
    ('in_strength', 'Total credit trans. volume per account'),
    ('out_strength', 'Total debit trans. volume per account'),
]


def fmt(v):
    if pandas.isna(v):
        return r'\np{nan}'
    if abs(v) >= 1000:
        return r'\np{' + str(int(round(v / 1000))) + '}K'
    if float(v).is_integer():
        return r'\np{' + str(int(v)) + '}'
    return r'\np{' + f'{v:.2f}' + '}'


FEATURES_WITHOUT_AVG_PER_DAY = {'unique_in_degree', 'unique_out_degree'}
NO_VALUE = '-'


def main():
    rabobank_internal_name, _, rabobank_days = next(
        row for row in DATASET_DISPLAY_ORDER if row[0] == RABOBANK_PLUS_NAME
    )
    rabobank_stats = pandas.read_csv(DATASET_STATS_RESULTS_DIR + rabobank_internal_name + '_stats.csv')
    rabobank_avg_per_day = {
        feature: rabobank_stats[feature].mean() / rabobank_days
        for feature, _ in FEATURE_ORDER
    }

    lines = [
        r'{\setlength{\tabcolsep}{8pt}',
        r'\begin{tabular}{l|lrrrrr}',
        r'\hline',
        r'\textbf{Data set} & \textbf{Property} & \textbf{Max} & \textbf{Min} & \textbf{Avg} & \textbf{Avg per day} & \textbf{Ratio to ref.} \\',
        r'\hline',
    ]

    for internal_name, display_name, days in DATASET_DISPLAY_ORDER:
        dataset_stats = pandas.read_csv(DATASET_STATS_RESULTS_DIR + internal_name + '_stats.csv')
        lines.append(r'\multirow{' + str(len(FEATURE_ORDER)) + '}{*}{' + display_name + '}')
        for feature, feature_label in FEATURE_ORDER:
            col = dataset_stats[feature]
            mean_val = col.mean()
            avg_per_day = mean_val / days
            rabobank_raw = rabobank_avg_per_day[feature]
            ratio = avg_per_day / rabobank_raw if rabobank_raw else float('nan')
            hide_per_day = feature in FEATURES_WITHOUT_AVG_PER_DAY
            cells = [
                fmt(col.max()),
                fmt(col.min()),
                fmt(mean_val),
                NO_VALUE if hide_per_day else fmt(avg_per_day),
                NO_VALUE if hide_per_day else fmt(ratio),
            ]
            lines.append('& ' + feature_label + ' & ' + ' & '.join(cells) + r' \\')
        lines.append(r'\hline')

    lines.append(r'\end{tabular}}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
