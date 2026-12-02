from src.dataset.amlsim import loader as amlsim_loader
from src.dataset.amlworld import loader as amlworld_loader
from src.dataset.berka import loader as berka_loader
from src.dataset.rabo import loader as rabo_loader
from src.dataset.samld import loader as samld_loader
from src.experiments import (
    dataset_auc_per_feature,
    dataset_stats,
    dataset_stats_ploter,
    dataset_stats_table,
    dataset_timestamp_ploter,
)


def main():
    berka_loader.main()
    rabo_loader.main()
    amlsim_loader.main()
    amlworld_loader.main()
    samld_loader.main()

    dataset_stats.main()
    dataset_stats_ploter.main()
    dataset_stats_table.main()
    dataset_timestamp_ploter.main()
    dataset_auc_per_feature.main()


if __name__ == '__main__':
    main()
