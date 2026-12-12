"""Dataset loading, filtering, and deterministic splitting utilities."""

from typing import Optional

from datasets import DatasetDict, load_dataset


def load_cnn_dailymail_subset(
    dataset_id: str = "abisee/cnn_dailymail",
    dataset_config: str = "3.0.0",
    text_col: str = "article",
    summary_col: str = "highlights",
    subset_train: Optional[int] = 4000,
    subset_val: Optional[int] = 200,
    subset_test: Optional[int] = 500,
    seed: int = 42,
) -> DatasetDict:
    """Load CNN/DailyMail with official train/validation/test splits and clean subsets."""
    raw_datasets = load_dataset(dataset_id, dataset_config)

    for split_name in ("train", "validation", "test"):
        if split_name not in raw_datasets:
            raise ValueError(f"Expected split '{split_name}' in {dataset_id} ({dataset_config}).")

    def _is_valid(example: dict) -> bool:
        article = example[text_col]
        summary = example[summary_col]
        return (
            isinstance(article, str)
            and isinstance(summary, str)
            and len(article.strip()) > 100
            and len(summary.strip()) > 20
        )

    for split_name, limit in (
        ("train", subset_train),
        ("validation", subset_val),
        ("test", subset_test),
    ):
        ds = raw_datasets[split_name].shuffle(seed=seed)
        if limit is not None:
            # Oversample slightly before filtering to hit target subset size quickly
            pool = min(len(ds), int(limit * 1.1) + 50)
            ds = ds.select(range(pool)).filter(_is_valid)
            ds = ds.select(range(min(limit, len(ds))))
        else:
            ds = ds.filter(_is_valid)
        if len(ds) == 0:
            raise ValueError(f"Split '{split_name}' is empty after filtering.")
        raw_datasets[split_name] = ds

    return raw_datasets
