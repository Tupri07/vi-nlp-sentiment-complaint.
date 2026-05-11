"""
src/inference/predictor.py
-----------------------------------------
Inference pipeline cho production.

Hỗ trợ:
  - Predict bằng PhoBERT multi-task model
  - Predict bằng TF-IDF baseline
  - Single text hoặc batch
  - Output chuẩn với probabilities

Cách dùng:
    predictor = Predictor.from_checkpoint("checkpoints/best_model.pt")
    result = predictor.predict("Sản phẩm rất tệ, yêu cầu hoàn tiền!")
    print(result)
    # {
    #   "text": "...",
    #   "sentiment": "Negative",
    #   "sentiment_confidence": 0.92,
    #   "sentiment_probabilities": {"Positive": 0.03, "Negative": 0.92, "Neutral": 0.05},
    #   "complaint": "Complaint",
    #   "complaint_confidence": 0.89,
    # }
"""

import sys
import os
import logging
import torch
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Union

# Thêm src vào path
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

SENTIMENT_LABELS = {0: "Positive", 1: "Negative", 2: "Neutral"}
COMPLAINT_LABELS = {0: "No Complaint", 1: "Complaint"}
SENTIMENT_LABELS_VI = {0: "Tích cực", 1: "Tiêu cực", 2: "Trung tính"}
COMPLAINT_LABELS_VI = {0: "Không khiếu nại", 1: "Có khiếu nại"}


class PhoBERTPredictor:
    """
    Inference với Multi-task PhoBERT.

    Load từ checkpoint được lưu bởi trainer.py.
    """

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 256,
        quantize: bool = False,
    ):
        """
        Args:
            checkpoint_path: Path đến best_model.pt
            tokenizer_path: Path đến thư mục tokenizer (mặc định: cùng thư mục)
            device: "cuda" / "cpu" (auto nếu None)
            max_length: Max token length
            quantize: Có sử dụng quantization (INT8) để nén model không
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.quantize = quantize

        # Load checkpoint
        self._load_checkpoint(checkpoint_path, tokenizer_path)

    def _load_checkpoint(self, checkpoint_path: str, tokenizer_path: Optional[str]) -> None:
        """Load model và tokenizer từ checkpoint."""
        from models.multitask_phobert import MultiTaskPhoBERT
        from transformers import AutoTokenizer

        logger.info(f"Loading checkpoint: {checkpoint_path}")
        # weights_only=True để tránh RCE từ checkpoint độc hại (PyTorch >= 2.0)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            # Fallback cho PyTorch version cũ không hỗ trợ weights_only
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint.get("config", {})

        # Model
        model_name = config.get("phobert", {}).get("model_name", "vinai/phobert-base")
        # Khôi phục class weights từ checkpoint để đồng nhất với lúc train
        sentiment_weights = None
        if "sentiment_class_weights" in checkpoint and checkpoint["sentiment_class_weights"] is not None:
            sentiment_weights = torch.tensor(checkpoint["sentiment_class_weights"], dtype=torch.float32)
            logger.info(f"Loaded sentiment class weights from checkpoint: {sentiment_weights.numpy().round(3)}")

        self.model = MultiTaskPhoBERT(
            model_name=model_name,
            num_sentiment_labels=3,
            dropout=0.0,   # Không dropout khi inference
            lambda_complaint=config.get("training", {}).get("lambda_complaint", 0.5),
            sentiment_class_weights=sentiment_weights,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        if self.quantize and self.device == "cpu":
            logger.info("Applying Dynamic Quantization (INT8)...")
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
            logger.info("Quantization complete!")
        
        logger.info("Model loaded successfully!")

        # Tokenizer
        tok_path = tokenizer_path or str(Path(checkpoint_path).parent / "tokenizer")
        if Path(tok_path).exists():
            self.tokenizer = AutoTokenizer.from_pretrained(tok_path)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.info("Tokenizer loaded!")

    def _preprocess_text(self, text: str) -> Dict:
        """Tokenize text thành tensors."""
        # Import cleaner
        try:
            from preprocessing.text_cleaner import TextCleaner
            cleaner = TextCleaner(use_word_segment=False)
            clean_text = cleaner.clean(text) or text
        except Exception:
            clean_text = text

        encoding = self.tokenizer(
            clean_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoding.items()}

    def predict(self, text: str) -> Dict:
        """
        Predict cho 1 text.

        Returns:
            Dict với sentiment + complaint predictions
        """
        inputs = self._preprocess_text(text)

        with torch.no_grad():
            preds = self.model.predict(
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs.get("token_type_ids"),
            )

        # Sentiment
        sent_idx = int(preds["sentiment_pred"][0])
        sent_proba = preds["sentiment_proba"][0]

        # Complaint
        comp_idx = int(preds["complaint_pred"][0])
        comp_proba = float(preds["complaint_proba"][0])

        return {
            "text": text,
            "sentiment": SENTIMENT_LABELS[sent_idx],
            "sentiment_vi": SENTIMENT_LABELS_VI[sent_idx],
            "sentiment_confidence": float(sent_proba[sent_idx]),
            "sentiment_probabilities": {
                SENTIMENT_LABELS[i]: float(sent_proba[i]) for i in range(3)
            },
            "complaint": COMPLAINT_LABELS[comp_idx],
            "complaint_vi": COMPLAINT_LABELS_VI[comp_idx],
            "complaint_confidence": comp_proba if comp_idx == 1 else (1 - comp_proba),
            "complaint_probability": comp_proba,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict cho danh sách texts."""
        return [self.predict(text) for text in texts]


class BaselinePredictor:
    """
    Inference với TF-IDF baseline models.
    Load các models đã được train và lưu bởi train_baseline.py.
    """

    def __init__(self, model_dir: str = "checkpoints/baseline"):
        self.model_dir = Path(model_dir)
        self.sentiment_model = None
        self.complaint_model = None
        self._load_models()

    def _load_models(self) -> None:
        """Auto-detect và load best baseline models."""
        try:
            from preprocessing.text_cleaner import TextCleaner
            self.cleaner = TextCleaner(use_word_segment=False)
        except Exception:
            self.cleaner = None

        # Load sentiment model (ưu tiên SVC nếu có)
        for clf_type in ["svc", "lr"]:
            path = self.model_dir / f"baseline_sentiment_{clf_type}.pkl"
            if path.exists():
                self.sentiment_model = joblib.load(path)
                self.sentiment_model_type = clf_type
                logger.info(f"Loaded sentiment baseline: {path}")
                break

        # Load complaint model
        for clf_type in ["svc", "lr"]:
            path = self.model_dir / f"baseline_complaint_{clf_type}.pkl"
            if path.exists():
                self.complaint_model = joblib.load(path)
                self.complaint_model_type = clf_type
                logger.info(f"Loaded complaint baseline: {path}")
                break

        if not self.sentiment_model:
            logger.warning("Không tìm thấy sentiment baseline model!")
        if not self.complaint_model:
            logger.warning("Không tìm thấy complaint baseline model!")

    def _clean_text(self, text: str) -> str:
        if self.cleaner:
            return self.cleaner.clean(text) or text
        return text

    def predict(self, text: str) -> Dict:
        """Predict cho 1 text."""
        clean_text = self._clean_text(text)
        result = {"text": text}

        # Sentiment
        if self.sentiment_model:
            sent_proba = self.sentiment_model.predict_proba([clean_text])[0]
            sent_idx = int(np.argmax(sent_proba))
            result.update({
                "sentiment": SENTIMENT_LABELS[sent_idx],
                "sentiment_vi": SENTIMENT_LABELS_VI[sent_idx],
                "sentiment_confidence": float(sent_proba[sent_idx]),
                "sentiment_probabilities": {
                    SENTIMENT_LABELS[i]: float(sent_proba[i]) for i in range(len(sent_proba))
                },
            })

        # Complaint
        if self.complaint_model:
            comp_proba = self.complaint_model.predict_proba([clean_text])[0]
            comp_idx = int(np.argmax(comp_proba))
            result.update({
                "complaint": COMPLAINT_LABELS[comp_idx],
                "complaint_vi": COMPLAINT_LABELS_VI[comp_idx],
                "complaint_confidence": float(comp_proba[comp_idx]),
                "complaint_probability": float(comp_proba[1]) if len(comp_proba) > 1 else float(comp_proba[0]),
            })

        return result


class Predictor:
    """
    Unified predictor wrapper - tự động chọn PhoBERT hoặc Baseline.
    """

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        model_type: str = "phobert",
        **kwargs,
    ) -> Union["PhoBERTPredictor", "BaselinePredictor"]:
        """
        Factory method để tạo predictor phù hợp.

        Args:
            checkpoint_path: Path đến checkpoint file hoặc model dir
            model_type: "phobert" hoặc "baseline"
        """
        if model_type == "phobert":
            return PhoBERTPredictor(checkpoint_path, quantize=kwargs.get("quantize", False), **kwargs)
        elif model_type == "baseline":
            return BaselinePredictor(checkpoint_path)
        else:
            raise ValueError(f"model_type không hợp lệ: {model_type}")

    @staticmethod
    def format_result(result: Dict, verbose: bool = True) -> str:
        """Format kết quả predict thành chuỗi dễ đọc."""
        lines = [
            f"📝 Input: {result.get('text', '')[:100]}...",
            "",
            f"😊 Sentiment: {result.get('sentiment_vi', result.get('sentiment', 'N/A'))}",
            f"   Confidence: {result.get('sentiment_confidence', 0):.1%}",
        ]

        if verbose and "sentiment_probabilities" in result:
            lines.append("   Phân phối xác suất:")
            for label, prob in result["sentiment_probabilities"].items():
                bar = "█" * int(prob * 20)
                lines.append(f"     {label:10s}: {bar} {prob:.1%}")

        lines.extend([
            "",
            f"🚨 Khiếu nại: {result.get('complaint_vi', result.get('complaint', 'N/A'))}",
            f"   Confidence: {result.get('complaint_confidence', 0):.1%}",
            f"   P(Complaint): {result.get('complaint_probability', 0):.1%}",
        ])

        return "\n".join(lines)


# ============================================================
# Demo
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("Demo Predictor với Baseline (nếu đã train)")
    print("Lưu ý: Cần chạy train_baseline.py trước\n")

    sample_texts = [
        "Sản phẩm rất tốt, giao hàng nhanh, sẽ mua lại!",
        "Hàng tệ quá, khác hoàn toàn so với ảnh, yêu cầu hoàn tiền!",
        "Bình thường, không có gì đặc biệt.",
        "Đã liên hệ shop 5 lần nhưng không ai phản hồi, muốn khiếu nại!",
    ]

    # Thử load baseline nếu có
    baseline_dir = "checkpoints/baseline"
    if Path(baseline_dir).exists():
        try:
            predictor = BaselinePredictor(model_dir=baseline_dir)
            for text in sample_texts:
                result = predictor.predict(text)
                print(Predictor.format_result(result))
                print("-" * 50)
        except Exception as e:
            print(f"Lỗi load baseline: {e}")
    else:
        print(f"Chưa có baseline models tại {baseline_dir}")
        print("Chạy: python src/baseline/train_baseline.py --task all")
