"""
src/baseline/tfidf_model.py
-----------------------------------------
TF-IDF vectorizer + Logistic Regression / LinearSVC baseline.

Hỗ trợ 2 task:
  - sentiment: 3-class (Positive/Negative/Neutral)
  - complaint: binary (Complaint/Non-complaint)

Pipeline:
  TF-IDF → [Optional: SelectKBest] → Logistic Regression / LinearSVC

Giả định:
  - Dữ liệu đã được tiền xử lý (cleaned_text)
  - Label -1 bị bỏ qua (sample không có nhãn cho task tương ứng)
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.calibration import CalibratedClassifierCV

logger = logging.getLogger(__name__)


# ============================================================
# Label Mappings
# ============================================================
SENTIMENT_LABEL_NAMES = {0: "Positive", 1: "Negative", 2: "Neutral"}
COMPLAINT_LABEL_NAMES = {0: "No Complaint", 1: "Complaint"}


# ============================================================
# BaselineModel - Wrapper cho TF-IDF + Classifier
# ============================================================
class BaselineModel:
    """
    TF-IDF + Classifier pipeline cho 1 task.

    Attributes:
        task: "sentiment" hoặc "complaint"
        classifier_type: "lr" (Logistic Regression) hoặc "svc" (LinearSVC)
        pipeline: sklearn Pipeline object
    """

    def __init__(
        self,
        task: str,
        classifier_type: str = "lr",
        tfidf_config: dict = None,
        classifier_config: dict = None,
    ):
        """
        Args:
            task: "sentiment" hoặc "complaint"
            classifier_type: "lr" hoặc "svc"
            tfidf_config: Config cho TfidfVectorizer
            classifier_config: Config cho classifier
        """
        assert task in ["sentiment", "complaint"], f"Task không hợp lệ: {task}"
        assert classifier_type in ["lr", "svc"], f"Classifier không hợp lệ: {classifier_type}"

        self.task = task
        self.classifier_type = classifier_type
        self.label_names = SENTIMENT_LABEL_NAMES if task == "sentiment" else COMPLAINT_LABEL_NAMES
        self.pipeline = None
        self.tfidf_config = tfidf_config or {}
        self.classifier_config = classifier_config or {}

    def build_pipeline(self) -> Pipeline:
        """Tạo sklearn Pipeline: TF-IDF → Classifier."""
        # TF-IDF Vectorizer
        tfidf = TfidfVectorizer(
            max_features=self.tfidf_config.get("max_features", 50000),
            ngram_range=tuple(self.tfidf_config.get("ngram_range", [1, 2])),
            sublinear_tf=self.tfidf_config.get("sublinear_tf", True),
            min_df=self.tfidf_config.get("min_df", 2),
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",  # Hỗ trợ tiếng Việt có dấu
            strip_accents=None,              # KHÔNG bỏ dấu tiếng Việt
        )

        # Classifier
        if self.classifier_type == "lr":
            clf = LogisticRegression(
                C=self.classifier_config.get("C", 1.0),
                max_iter=self.classifier_config.get("max_iter", 1000),
                solver=self.classifier_config.get("solver", "lbfgs"),
                class_weight="balanced",
                random_state=42,
            )
        else:  # LinearSVC
            # LinearSVC không trả về probability nên wrap bằng CalibratedClassifierCV
            svc = LinearSVC(
                C=self.classifier_config.get("C", 1.0),
                max_iter=self.classifier_config.get("max_iter", 2000),
                class_weight="balanced",
                random_state=42,
            )
            clf = CalibratedClassifierCV(svc, cv=3)

        self.pipeline = Pipeline([
            ("tfidf", tfidf),
            ("classifier", clf),
        ])
        return self.pipeline

    def train(self, texts: list, labels: list) -> "BaselineModel":
        """
        Train model.

        Args:
            texts: Danh sách text đã được tiền xử lý
            labels: Danh sách nhãn (integer)
        """
        if self.pipeline is None:
            self.build_pipeline()

        logger.info(f"Training {self.classifier_type.upper()} cho task '{self.task}'...")
        logger.info(f"  Train size: {len(texts)}")
        logger.info(f"  Label distribution: {pd.Series(labels).value_counts().to_dict()}")

        self.pipeline.fit(texts, labels)
        logger.info("Training hoàn thành!")
        return self

    def predict(self, texts: list) -> np.ndarray:
        """Predict labels."""
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list) -> np.ndarray:
        """Predict probabilities."""
        return self.pipeline.predict_proba(texts)

    def evaluate(self, texts: list, labels: list) -> Dict:
        """
        Đánh giá model trên test set.

        Returns:
            Dict chứa tất cả metrics
        """
        preds = self.predict(texts)
        label_names_list = [self.label_names[i] for i in sorted(self.label_names.keys())]

        metrics = {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
            "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
            "weighted_f1": f1_score(labels, preds, average="weighted"),
            "report": classification_report(
                labels, preds,
                target_names=label_names_list,
                digits=4, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(labels, preds),
            "predictions": preds,
        }
        return metrics

    def save(self, save_dir: str) -> str:
        """Lưu model về disk."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        filename = f"baseline_{self.task}_{self.classifier_type}.pkl"
        save_path = save_dir / filename
        joblib.dump(self.pipeline, save_path)
        logger.info(f"Đã lưu model: {save_path}")
        return str(save_path)

    @classmethod
    def load(cls, model_path: str, task: str, classifier_type: str) -> "BaselineModel":
        """
        Load model từ disk.

        ⚠️ SECURITY: joblib.load() sử dụng pickle, có nguy cơ RCE nếu load file
        từ nguồn không đáng tin cậy. Chỉ load model từ checkpoint do chính bạn tạo ra.
        """
        instance = cls(task=task, classifier_type=classifier_type)
        instance.pipeline = joblib.load(model_path)
        logger.info(f"Đã load model: {model_path}")
        return instance


# ============================================================
# Utility functions
# ============================================================
def load_task_data(
    df: pd.DataFrame,
    task: str
) -> Tuple[list, list]:
    """
    Lọc DataFrame để lấy samples có nhãn cho task tương ứng.

    Returns:
        (texts, labels) - chỉ gồm samples có label != -1
    """
    label_col = "sentiment_label" if task == "sentiment" else "complaint_label"
    valid = df[df[label_col] != -1].copy()

    if len(valid) == 0:
        logger.warning(f"Không có sample nào có nhãn cho task '{task}'!")
        return [], []

    # Dùng cleaned_text nếu có, fallback về text
    text_col = "cleaned_text" if "cleaned_text" in valid.columns else "text"
    # Xử lý NaN
    valid = valid[valid[text_col].notna()]

    texts = valid[text_col].tolist()
    labels = valid[label_col].tolist()
    return texts, labels


def print_metrics_table(metrics: Dict, model_name: str, task: str) -> None:
    """In metrics theo định dạng bảng đẹp."""
    print("\n" + "=" * 60)
    print(f"KẾTQUẢ: {model_name} | Task: {task.upper()}")
    print("=" * 60)
    print(f"  Accuracy      : {metrics['accuracy']:.4f}")
    print(f"  Macro F1      : {metrics['macro_f1']:.4f}  ← Chỉ số chính")
    print(f"  Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall  : {metrics['macro_recall']:.4f}")
    print(f"  Weighted F1   : {metrics['weighted_f1']:.4f}")
    print("\nClassification Report:")
    print(metrics["report"])
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    print("=" * 60)


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)

    # Dữ liệu giả để test module
    train_texts = [
        "sản phẩm rất tốt giao hàng nhanh",
        "hàng tệ không như mô tả thất vọng",
        "bình thường không có gì đặc biệt",
        "chất lượng xuất sắc sẽ mua lại",
        "giao hàng chậm shop không phản hồi",
    ] * 20

    sentiment_labels = [0, 1, 2, 0, 1] * 20
    complaint_labels = [0, 1, 0, 0, 1] * 20

    # Test Logistic Regression - Sentiment
    model = BaselineModel(task="sentiment", classifier_type="lr")
    model.train(train_texts, sentiment_labels)
    metrics = model.evaluate(train_texts, sentiment_labels)
    print_metrics_table(metrics, "TF-IDF + LR", "sentiment")

    # Test LinearSVC - Complaint
    model2 = BaselineModel(task="complaint", classifier_type="svc")
    model2.train(train_texts, complaint_labels)
    metrics2 = model2.evaluate(train_texts, complaint_labels)
    print_metrics_table(metrics2, "TF-IDF + SVC", "complaint")
