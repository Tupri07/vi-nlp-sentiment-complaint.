"""
src/baseline/train_baseline.py
-----------------------------------------
Script train và đánh giá baseline models.

Cách chạy:
    python train_baseline.py --task sentiment --classifier lr
    python train_baseline.py --task complaint --classifier svc
    python train_baseline.py --task all   # Train tất cả
"""

import sys
import os
import yaml
import json
import logging
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Thêm src vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

from baseline.tfidf_model import BaselineModel, load_task_data, print_metrics_table
# from evaluation.evaluator import save_metrics_json  # unused

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train TF-IDF Baseline Models")
    parser.add_argument(
        "--task", type=str, default="all",
        choices=["sentiment", "complaint", "all"],
        help="Task cần train"
    )
    parser.add_argument(
        "--classifier", type=str, default="both",
        choices=["lr", "svc", "both"],
        help="Classifier type"
    )
    parser.add_argument(
        "--config", type=str,
        default=str(Path(__file__).parent.parent.parent / "configs" / "config.yaml"),
        help="Path đến config.yaml"
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Override data directory"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed (mặc định: 42)"
    )
    return parser.parse_args()


def load_processed_data(config: dict, data_dir: str = None) -> dict:
    """Load dữ liệu đã xử lý từ CSV."""
    data_dir = data_dir or config.get("paths", {}).get("processed_data_dir", "data/processed")
    data_dir = Path(data_dir)

    dfs = {}
    for split in ["train", "val", "test"]:
        path = data_dir / f"{split}.csv"
        if path.exists():
            dfs[split] = pd.read_csv(path, encoding="utf-8")
            logger.info(f"Loaded {split}: {len(dfs[split])} samples")
        else:
            logger.warning(f"Không tìm thấy file: {path}")

    if not dfs:
        raise FileNotFoundError(f"Không có dữ liệu trong {data_dir}. Chạy data_loader.py trước!")

    return dfs


def train_and_evaluate(
    task: str,
    classifier_type: str,
    dfs: dict,
    config: dict,
    save_dir: str,
) -> dict:
    """
    Train và evaluate 1 model. Trả về dict metrics.

    Strategy:
        - Train trên 'train' split
        - Chọn model tốt nhất dựa trên 'val' split (Macro F1)
        - Report final metrics trên 'test' split
    """
    baseline_cfg = config.get("baseline", {})
    tfidf_cfg = baseline_cfg.get("tfidf", {})
    clf_cfg = baseline_cfg.get(
        "logistic_regression" if classifier_type == "lr" else "svc",
        {}
    )

    model = BaselineModel(
        task=task,
        classifier_type=classifier_type,
        tfidf_config=tfidf_cfg,
        classifier_config=clf_cfg,
    )
    model.build_pipeline()

    # Load train data
    train_texts, train_labels = load_task_data(dfs["train"], task)
    if not train_texts:
        logger.error(f"Không có training data cho task '{task}'!")
        return {}

    # Train
    model.train(train_texts, train_labels)

    results = {}

    # Validate
    if "val" in dfs:
        val_texts, val_labels = load_task_data(dfs["val"], task)
        if val_texts:
            val_metrics = model.evaluate(val_texts, val_labels)
            results["val"] = val_metrics
            logger.info(f"Val Macro-F1: {val_metrics['macro_f1']:.4f}")
            print_metrics_table(val_metrics, f"TF-IDF + {classifier_type.upper()} [VAL]", task)

    # Test
    if "test" in dfs:
        test_texts, test_labels = load_task_data(dfs["test"], task)
        if test_texts:
            test_metrics = model.evaluate(test_texts, test_labels)
            results["test"] = test_metrics
            print_metrics_table(test_metrics, f"TF-IDF + {classifier_type.upper()} [TEST]", task)

    # Save model
    model_path = model.save(save_dir)
    results["model_path"] = model_path

    # Save metrics
    metrics_to_save = {
        split: {k: v for k, v in m.items() if k not in ["predictions", "confusion_matrix", "report"]}
        for split, m in results.items()
        if isinstance(m, dict) and "macro_f1" in m
    }

    metrics_file = Path(save_dir) / f"metrics_{task}_{classifier_type}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2, default=str)
    logger.info(f"Đã lưu metrics: {metrics_file}")

    return results


def compare_classifiers(
    task: str,
    results_lr: dict,
    results_svc: dict,
) -> str:
    """So sánh LR vs SVC và chọn model tốt nhất."""
    eval_split = "val" if "val" in results_lr else "test"

    f1_lr = results_lr.get(eval_split, {}).get("macro_f1", 0)
    f1_svc = results_svc.get(eval_split, {}).get("macro_f1", 0)

    winner = "lr" if f1_lr >= f1_svc else "svc"
    print(f"\n{'='*50}")
    print(f"SO SÁNH BASELINE - Task: {task.upper()}")
    print(f"{'='*50}")
    print(f"  LR  Macro-F1 [{eval_split}]: {f1_lr:.4f}")
    print(f"  SVC Macro-F1 [{eval_split}]: {f1_svc:.4f}")
    print(f"  🏆 Best baseline: {winner.upper()}")
    print(f"{'='*50}")
    return winner


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    args = parse_args()

    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load data
    dfs = load_processed_data(config, args.data_dir)

    # Set seed nếu override
    if args.seed is not None:
        import random as _random
        _random.seed(args.seed)
        np.random.seed(args.seed)
        logger.info(f"Seed set to: {args.seed}")

    # Save dir
    save_dir = config.get("paths", {}).get("baseline_model_dir", "checkpoints/baseline")
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Xác định tasks và classifiers cần train
    tasks = ["sentiment", "complaint"] if args.task == "all" else [args.task]
    classifiers = ["lr", "svc"] if args.classifier == "both" else [args.classifier]

    all_results = {}
    best_baselines = {}

    for task in tasks:
        task_results = {}
        for clf_type in classifiers:
            logger.info(f"\n{'#'*60}")
            logger.info(f"# Train: TF-IDF + {clf_type.upper()} | Task: {task.upper()}")
            logger.info(f"{'#'*60}")

            results = train_and_evaluate(task, clf_type, dfs, config, save_dir)
            task_results[clf_type] = results

        # Chọn best baseline
        if "lr" in task_results and "svc" in task_results:
            best = compare_classifiers(task, task_results["lr"], task_results["svc"])
            best_baselines[task] = best
        elif classifiers:
            best_baselines[task] = classifiers[0]

        all_results[task] = task_results

    # In tổng kết
    print("\n" + "=" * 60)
    print("TỔNG KẾT BASELINE")
    print("=" * 60)
    for task, best in best_baselines.items():
        best_test_f1 = all_results[task].get(best, {}).get("test", {}).get("macro_f1", "N/A")
        print(f"  Task {task:10s}: Best = {best.upper()}, Test Macro-F1 = {best_test_f1}")
    print("=" * 60)
    print(f"\nModels saved to: {save_dir}")

    # Save summary
    summary = {
        "best_baselines": best_baselines,
        "summary": {
            task: {
                clf: {
                    "val_macro_f1": all_results[task].get(clf, {}).get("val", {}).get("macro_f1"),
                    "test_macro_f1": all_results[task].get(clf, {}).get("test", {}).get("macro_f1"),
                }
                for clf in classifiers
            }
            for task in tasks
        }
    }
    summary_path = Path(save_dir) / "baseline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
