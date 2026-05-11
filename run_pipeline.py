"""
run_pipeline.py
-----------------------------------------
Script chạy end-to-end toàn bộ pipeline từ A đến Z.
Dùng cho việc demo hoặc chạy lại nhanh.

Cách chạy:
    python run_pipeline.py                    # Chạy tất cả
    python run_pipeline.py --step data        # Chỉ tạo data
    python run_pipeline.py --step baseline    # Chỉ train baseline
    python run_pipeline.py --step phobert     # Chỉ train PhoBERT
    python run_pipeline.py --step evaluate    # Chỉ đánh giá
"""

import sys
import os
import yaml
import argparse
import logging
import subprocess
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
CONFIG = str(ROOT / "configs" / "config.yaml")


def run_step(script: str, *args, cwd: str = None) -> int:
    """Chạy một script Python và trả về exit code."""
    cmd = [sys.executable, script] + list(args)
    logger.info(f"Chạy: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd or str(ROOT))
    return result.returncode


def step_data():
    """Bước 1: Chuẩn bị và tiền xử lý dữ liệu."""
    logger.info("\n" + "="*60)
    logger.info("BƯỚC 1: CHUẨN BỊ DỮ LIỆU")
    logger.info("="*60)
    script = str(ROOT / "src" / "preprocessing" / "data_loader.py")
    return run_step(script)


def step_baseline():
    """Bước 2: Train baseline models."""
    logger.info("\n" + "="*60)
    logger.info("BƯỚC 2: TRAIN BASELINE (TF-IDF)")
    logger.info("="*60)
    script = str(ROOT / "src" / "baseline" / "train_baseline.py")
    return run_step(script, "--task", "all", "--classifier", "both", "--config", CONFIG)


def step_phobert():
    """Bước 3: Train PhoBERT multi-task."""
    logger.info("\n" + "="*60)
    logger.info("BƯỚC 3: TRAIN PHOBERT MULTI-TASK")
    logger.info("="*60)
    
    # Kiểm tra môi trường GPU
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            device_name = torch.cuda.get_device_name(0)
            logger.info(f"✅ Phát hiện GPU: {device_name}")
            logger.info(f"✅ VRAM khả dụng: {vram_gb:.2f} GB")
            if vram_gb < 6.0:
                logger.warning("⚠️ VRAM dưới 6GB. Cấu hình batch=8, max_len=128 và mixed precision (fp16) đã được áp dụng để tránh OOM.")
        else:
            logger.warning("⚠️ KHÔNG phát hiện GPU! Đang chạy trên CPU (rất chậm).")
    except ImportError:
        logger.warning("⚠️ Không import được PyTorch để kiểm tra GPU.")

    script = str(ROOT / "src" / "training" / "trainer.py")
    args = ["--config", CONFIG]
    if hasattr(RUN_ARGS, 'resume') and RUN_ARGS.resume:
        args += ["--resume", RUN_ARGS.resume]
    return run_step(script, *args)


def step_evaluate():
    """Bước 4: Đánh giá và tạo báo cáo."""
    logger.info("\n" + "="*60)
    logger.info("BƯỚC 4: ĐÁNH GIÁ & BÁO CÁO")
    logger.info("="*60)
    script = str(ROOT / "src" / "evaluation" / "evaluator.py")
    return run_step(script)


def step_demo():
    """Bước 5: Chạy Streamlit demo."""
    logger.info("\n" + "="*60)
    logger.info("BƯỚC 5: STREAMLIT DEMO")
    logger.info("="*60)
    app_path = str(ROOT / "app" / "streamlit_app.py")
    cmd = ["streamlit", "run", app_path]
    logger.info(f"Chạy: {' '.join(cmd)}")
    import subprocess
    subprocess.run(cmd)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Vietnamese Sentiment/Complaint Pipeline")
    parser.add_argument(
        "--step", type=str, default="all",
        choices=["all", "data", "baseline", "phobert", "evaluate", "demo"],
        help="Bước cần chạy"
    )
    parser.add_argument(
        "--skip_phobert", action="store_true",
        help="Bỏ qua bước train PhoBERT (chỉ chạy baseline)"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Đường dẫn checkpoint để train tiếp PhoBERT"
    )
    return parser.parse_args()


RUN_ARGS = None


def main():
    global RUN_ARGS
    RUN_ARGS = parse_args()
    args = RUN_ARGS

    print("\n" + "=" * 70)
    print("HỆ THỐNG PHÂN TÍCH CẢM XÚC ĐA NHIỆM & PHÁT HIỆN KHIẾU NẠI")
    print("Tiếng Việt | TMĐT | PhoBERT Multi-task Learning")
    print("=" * 70)

    steps = {
        "data": step_data,
        "baseline": step_baseline,
        "phobert": step_phobert,
        "evaluate": step_evaluate,
        "demo": step_demo,
    }

    if args.step == "all":
        # Chạy theo thứ tự
        for step_name, step_fn in steps.items():
            if step_name == "phobert" and args.skip_phobert:
                logger.info("⏭️  Bỏ qua bước PhoBERT (--skip_phobert)")
                continue
            if step_name == "demo":
                logger.info("Demo Streamlit sẽ không auto-chạy trong mode 'all'.")
                logger.info("Chạy thủ công: streamlit run app/streamlit_app.py")
                continue

            code = step_fn()
            if code != 0:
                logger.error(f"Bước '{step_name}' thất bại (exit code {code})!")
                logger.info("Tiếp tục với bước tiếp theo...")
    else:
        step_fn = steps.get(args.step)
        if step_fn:
            step_fn()
        else:
            logger.error(f"Bước không hợp lệ: {args.step}")

    print("\n" + "=" * 70)
    print("PIPELINE HOÀN THÀNH!")
    print("Để chạy demo: streamlit run app/streamlit_app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
