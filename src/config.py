"""Centralized configuration for dataset loading, training, and bilingual demo."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectConfig:
    """Hyperparameters and paths for English BART summarization + Bilingual Demo."""

    # Main fine-tuned English model & dataset (fast & well-suited for Colab T4)
    model_checkpoint: str = "facebook/bart-base"
    dataset_id: str = "abisee/cnn_dailymail"
    dataset_config: str = "3.0.0"
    text_col: str = "article"
    summary_col: str = "highlights"

    # Optional Vietnamese model for bilingual demo support
    vi_local_model_dir: str = "./models/best_vit5_summarizer"
    vi_hub_model_id: str = "VietAI/vit5-base-vietnews-summarization"
    # Keep downloaded model files on the project drive instead of the default
    # user cache, which may be on a full system drive (for example C: on Windows).
    huggingface_cache_dir: str = "./models/huggingface_cache"

    # Sequence lengths (tokens)
    max_input_length: int = 512
    max_target_length: int = 128

    # Training hyperparameters (optimized for ~15-20 min runtime on Google Colab T4)
    batch_size: int = 4
    eval_batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 3
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42

    # Subset sizes (set to None on A100/V100 for full dataset)
    subset_train: int | None = 4000
    subset_val: int | None = 200
    subset_test: int | None = 500

    # Generation defaults (shared across test evaluation & demo)
    num_beams_eval: int = 2
    num_beams_test: int = 4
    min_gen_length: int = 24
    no_repeat_ngram_size: int = 3
    repetition_penalty: float = 1.2
    length_penalty: float = 1.2

    # Paths
    checkpoint_dir: str = "./bart-cnn-summarizer"
    best_model_dir: str = "./models/best_bart_cnn_summarizer"
    results_dir: str = "./results"
