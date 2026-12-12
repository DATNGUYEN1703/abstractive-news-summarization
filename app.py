"""Interactive Bilingual (EN + VI) Gradio demo for local presentation in VS Code."""

import os
from pathlib import Path
import threading
import time

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

from src.baseline import detect_language, lead_k_baseline
from src.config import ProjectConfig

CFG = ProjectConfig()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL_CACHE: dict[str, tuple[AutoTokenizer, AutoModelForSeq2SeqLM]] = {}
_MODEL_LOCK = threading.Lock()

SAMPLE_ARTICLES = [
    [
        "Auto-detect",
        "NASA's James Webb Space Telescope has captured new high-resolution infrared images of a distant "
        "star-forming region located 7,500 light-years from Earth. Scientists leading the international "
        "research team say the observations reveal dozens of young protostars previously hidden behind "
        "dense clouds of cosmic dust. The findings, published Tuesday in The Astrophysical Journal, will "
        "help astronomers refine models of how planetary systems form around sun-like stars. Researchers "
        "plan to schedule follow-up spectroscopic observations later this year to measure the chemical "
        "composition of the surrounding gas.",
    ],
    [
        "Auto-detect",
        "Sáng nay, Sở Giao thông Vận tải TP.HCM cho biết dự án mở rộng tuyến đường cửa ngõ phía Đông "
        "đã hoàn thành hơn 85% khối lượng thi công và dự kiến thông xe kỹ thuật vào cuối tháng này. "
        "Công trình có tổng mức đầu tư hơn 1.200 tỷ đồng, giúp giải quyết tình trạng ùn tắc kéo dài "
        "tại khu vực nút giao với cao tốc TP.HCM - Long Thành - Dầu Giây. Đại diện ban quản lý dự án "
        "cho biết các nhà thầu đang tăng cường nhân lực thi công ba ca để đảm bảo tiến độ và an toàn giao thông.",
    ],
]


def _resolve_en_model() -> tuple[str | None, str]:
    env_path = os.environ.get("BART_MODEL_PATH", "").strip()
    if env_path:
        return env_path, f"Using English model from BART_MODEL_PATH: `{env_path}`"
    local_dir = Path(CFG.best_model_dir)
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir), f"Fine-tuned English BART checkpoint available at `{local_dir}` (loads when requested)"
    return None, (
        f"Fine-tuned English checkpoint not found at `{local_dir}`. "
        "Run the Colab notebook, extract `colab_outputs.zip` into the project root, "
        "or set `BART_MODEL_PATH`."
    )


def _resolve_vi_model() -> str:
    env_path = os.environ.get("VIT5_MODEL_PATH", "").strip()
    if env_path:
        return env_path
    local_dir = Path(CFG.vi_local_model_dir)
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir)
    return CFG.vi_hub_model_id


def _load_seq2seq(model_source: str) -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
    with _MODEL_LOCK:
        if model_source not in _MODEL_CACHE:
            print(f"[App] Loading '{model_source}' on {DEVICE}...")
            try:
                tok = AutoTokenizer.from_pretrained(
                    model_source,
                    cache_dir=CFG.huggingface_cache_dir,
                )
            except TypeError:
                tok = AutoTokenizer.from_pretrained(
                    model_source,
                    use_fast=False,
                    cache_dir=CFG.huggingface_cache_dir,
                )
            # Stream checkpoint tensors into the model to avoid a second full-size
            # state-dict copy in RAM when loading a local checkpoint on CPU.
            mdl = AutoModelForSeq2SeqLM.from_pretrained(
                model_source,
                low_cpu_mem_usage=True,
                # ViT5 is large for CPU-only machines; half precision reduces
                # resident model memory. CUDA keeps the checkpoint's native dtype.
                torch_dtype=torch.float16 if DEVICE == "cpu" else None,
                cache_dir=CFG.huggingface_cache_dir,
            ).to(DEVICE)
            mdl.eval()
            _MODEL_CACHE[model_source] = (tok, mdl)
            print(f"[App] Loaded '{model_source}' successfully.")
        return _MODEL_CACHE[model_source]


EN_MODEL_SOURCE, EN_STATUS_MSG = _resolve_en_model()


def summarize_article(
    language_mode: str,
    article_text: str,
    min_len: int,
    max_len: int,
    num_beams: int,
    length_penalty: float,
) -> tuple[str, str, str]:
    """Generate abstractive summary (BART for EN / ViT5 for VI) and Lead-3 baseline."""
    if not article_text or len(article_text.strip()) < 30:
        return "Please paste a news article with at least 30 characters.", "", ""

    clean_text = article_text.strip()
    lead3_summary = lead_k_baseline(clean_text, k=3)

    if language_mode == "English (Fine-tuned BART)":
        lang = "en"
    elif language_mode == "Vietnamese (ViT5)":
        lang = "vi"
    else:
        lang = detect_language(clean_text)

    if lang == "en":
        if EN_MODEL_SOURCE is None:
            return (
                f"English model not available.\n{EN_STATUS_MSG}",
                lead3_summary,
                f"Language: English | Device: {DEVICE.upper()} | Baseline Lead-3 only",
            )
        model_source = EN_MODEL_SOURCE
        input_text = clean_text
        model_label = "Fine-tuned BART (EN)"
    else:
        model_source = _resolve_vi_model()
        input_text = clean_text if model_source == CFG.vi_local_model_dir else f"{clean_text}</s>"
        if model_source == CFG.vi_local_model_dir:
            input_text = f"summarize: {clean_text}"
        model_label = f"ViT5 ({model_source})"

    try:
        tok, mdl = _load_seq2seq(model_source)
    except (OSError, RuntimeError) as exc:
        if lang == "vi":
            return (
                "Không tải được mô hình ViT5. Hãy kiểm tra kết nối mạng và dung lượng ổ E.",
                lead3_summary,
                f"Cache: {CFG.huggingface_cache_dir} | {type(exc).__name__}: {str(exc)[:300]}",
            )
        return (
            "Could not load the English BART model. Check available memory and the local checkpoint.",
            lead3_summary,
            f"Model: {model_source} | {type(exc).__name__}: {str(exc)[:300]}",
        )

    start_time = time.perf_counter()
    inputs = tok(
        input_text,
        max_length=CFG.max_input_length,
        truncation=True,
        return_tensors="pt",
    ).to(DEVICE)

    decoder_start = (
        mdl.config.decoder_start_token_id
        if mdl.config.decoder_start_token_id is not None
        else mdl.config.bos_token_id
    )
    gen_config = GenerationConfig(
        bos_token_id=mdl.config.bos_token_id,
        eos_token_id=mdl.config.eos_token_id,
        pad_token_id=mdl.config.pad_token_id,
        decoder_start_token_id=decoder_start,
        min_length=int(min_len),
        max_length=None,
        max_new_tokens=int(max_len),
        num_beams=int(num_beams),
        length_penalty=float(length_penalty),
        no_repeat_ngram_size=CFG.no_repeat_ngram_size,
        repetition_penalty=CFG.repetition_penalty,
        early_stopping=True,
    )

    with torch.inference_mode():
        summary_ids = mdl.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            generation_config=gen_config,
        )

    summary = tok.decode(summary_ids[0], skip_special_tokens=True).strip()
    elapsed = time.perf_counter() - start_time

    orig_words = len(clean_text.split())
    sum_words = len(summary.split())
    ratio = (sum_words / orig_words * 100) if orig_words > 0 else 0.0
    stats = (
        f"Language: {'English' if lang == 'en' else 'Vietnamese'} | "
        f"Model: {model_label} | Device: {DEVICE.upper()} | Latency: {elapsed:.2f}s | "
        f"Words: {orig_words} -> {sum_words} ({ratio:.1f}%)"
    )
    return summary, lead3_summary, stats


def build_demo() -> gr.Blocks:
    """Construct the English Gradio interface with bilingual EN/VI support."""
    with gr.Blocks(title="Abstractive News Summarization (BART & ViT5)") as demo:
        gr.Markdown(
            "# Abstractive News Summarization Demo\n"
            f"- **Main Fine-tuned Model (English):** `{CFG.model_checkpoint}` on `CNN/DailyMail` ({EN_STATUS_MSG})\n"
            f"- **Bilingual Support (Vietnamese):** `{CFG.vi_hub_model_id}` (auto-loaded when Vietnamese text is pasted)\n"
            "- **Baseline Comparison:** Extractive `Lead-3`"
        )

        with gr.Row():
            with gr.Column(scale=3):
                lang_radio = gr.Radio(
                    choices=["Auto-detect", "English (Fine-tuned BART)", "Vietnamese (ViT5)"],
                    value="Auto-detect",
                    label="Article Language",
                )
                article_input = gr.Textbox(
                    lines=12,
                    label="News Article Input",
                    placeholder="Paste an English or Vietnamese news article here...",
                )
                with gr.Accordion("Decoding Parameters", open=False):
                    min_len_slider = gr.Slider(10, 100, value=CFG.min_gen_length, step=2, label="Min Length (tokens)")
                    max_len_slider = gr.Slider(48, 256, value=CFG.max_target_length, step=8, label="Max New Tokens")
                    beams_slider = gr.Slider(1, 5, value=CFG.num_beams_test, step=1, label="Beam Search (num_beams)")
                    penalty_slider = gr.Slider(0.5, 2.5, value=CFG.length_penalty, step=0.1, label="Length Penalty")

                submit_btn = gr.Button("Generate Summary", variant="primary")

            with gr.Column(scale=2):
                model_output = gr.Textbox(lines=6, label="Abstractive Summary (Seq2Seq Transformer)")
                lead3_output = gr.Textbox(lines=6, label="Extractive Baseline (Lead-3)")
                stats_output = gr.Textbox(lines=2, label="Execution Summary")

        gr.Examples(
            examples=SAMPLE_ARTICLES,
            inputs=[lang_radio, article_input],
            label="Sample News Articles (English & Vietnamese)",
        )

        submit_btn.click(
            fn=summarize_article,
            inputs=[lang_radio, article_input, min_len_slider, max_len_slider, beams_slider, penalty_slider],
            outputs=[model_output, lead3_output, stats_output],
        )
    return demo


if __name__ == "__main__":
    share_flag = os.environ.get("GRADIO_SHARE", "0") == "1"
    app = build_demo()
    app.launch(share=share_flag)
