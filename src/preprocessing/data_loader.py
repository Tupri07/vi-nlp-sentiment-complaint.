"""
src/preprocessing/data_loader.py
-----------------------------------------
Module load và adapter cho 2 dataset:
  - UIT-VSMEC: Sentiment analysis (Positive/Negative/Neutral + thêm nhãn cảm xúc)
  - UIT-ViOCD: Complaint detection (Complaint/Non-complaint)

Vì 2 dataset có format và nguồn gốc khác nhau, module này:
  1. Load từng dataset theo format gốc
  2. Chuẩn hóa về schema chung
  3. Tạo synthetic data nếu không có bản gốc
  4. Tiền xử lý và lưu về data/processed/

Schema chung:
    text (str): Văn bản gốc
    cleaned_text (str): Văn bản đã làm sạch
    sentiment_label (int): 0=Positive, 1=Negative, 2=Neutral, -1=N/A
    complaint_label (int): 0=No complaint, 1=Complaint, -1=N/A
    source (str): "vsmec" / "viocd" / "synthetic"
    split (str): "train" / "val" / "test"

Giả định quan trọng:
  - VSMEC chỉ có nhãn sentiment → complaint_label = -1
  - ViOCD chỉ có nhãn complaint → sentiment_label = -1
  - Khi train multi-task: dùng alternating batches, bỏ qua label -1
"""

import os
import random
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, List

from text_cleaner import TextCleaner

logger = logging.getLogger(__name__)

# ============================================================
# Mapping nhãn chuẩn
# ============================================================
SENTIMENT_LABEL_MAP = {
    # UIT-VSMEC có 7 nhãn cảm xúc, ta map về 3 nhãn sentiment
    "Positive": 0, "positive": 0, "pos": 0,
    "Negative": 1, "negative": 1, "neg": 1,
    "Neutral": 2, "neutral": 2, "neu": 2,
    # VSMEC extended emotions → map về 3 nhãn
    "Enjoyment": 0,   # Vui → Positive
    "Surprise": 2,    # Ngạc nhiên → Neutral (ambiguous)
    "Anger": 1,       # Tức → Negative
    "Sadness": 1,     # Buồn → Negative
    "Disgust": 1,     # Ghê → Negative
    "Fear": 1,        # Sợ → Negative
    "Other": 2,       # Khác → Neutral
    # Số nguyên
    0: 0, 1: 1, 2: 2,
}

COMPLAINT_LABEL_MAP = {
    "Complaint": 1, "complaint": 1, "1": 1, 1: 1,
    "Non-Complaint": 0, "non-complaint": 0,
    "No Complaint": 0, "no_complaint": 0,
    "0": 0, 0: 0,
}


# ============================================================
# Schema chuẩn - unified DataFrame schema
# ============================================================
UNIFIED_SCHEMA = ["text", "cleaned_text", "sentiment_label", "complaint_label", "source", "split"]


# ============================================================
# Synthetic Data Generator (dùng khi không có dataset thật)
# ============================================================
class SyntheticDataGenerator:
    """
    Tạo dữ liệu synthetic mô phỏng review thương mại điện tử tiếng Việt.
    Đây là dữ liệu để test pipeline - KHÔNG phải dữ liệu nghiên cứu thật.
    
    Giả định: Trong môi trường production, thay bằng UIT-VSMEC và UIT-ViOCD thật.
    """

    POSITIVE_TEMPLATES = [
        "Sản phẩm rất tốt, đúng như mô tả, giao hàng nhanh, sẽ mua lại.",
        "Hàng chất lượng, đóng gói cẩn thận, shop tư vấn nhiệt tình.",
        "Giao hàng siêu nhanh, sản phẩm đẹp hơn ảnh, rất hài lòng.",
        "Shop uy tín, hàng y hình, giao hàng đúng hẹn.",
        "Chất lượng tuyệt vời, giá cả hợp lý, sẽ ủng hộ lâu dài.",
        "Sản phẩm như mô tả, ship nhanh, cảm ơn shop.",
        "Hàng đẹp, bền, dùng tốt, giá hợp lý, recommend.",
        "Mua lần đầu mà ưng quá, chắc chắn sẽ quay lại mua tiếp.",
        "Hài lòng với sản phẩm và dịch vụ của shop.",
        "Sản phẩm tốt hơn mong đợi, giao hàng nhanh hơn dự kiến.",
    ]

    NEGATIVE_TEMPLATES = [
        "Hàng kém chất lượng, không như ảnh, rất thất vọng.",
        "Giao hàng quá chậm, 2 tuần vẫn chưa nhận được.",
        "Sản phẩm bị lỗi ngay từ đầu, chất liệu kém.",
        "Shop không như mô tả, màu sắc khác hoàn toàn.",
        "Đóng gói cẩu thả, hàng bị móp méo khi nhận.",
        "Chất lượng quá tệ, không xứng đáng với giá tiền.",
        "Rất thất vọng với sản phẩm này, không mua lại.",
        "Hàng không đúng size, shop không chịu đổi.",
        "Sản phẩm rất kém, mua về dùng không được.",
        "Tệ hơn mong đợi rất nhiều, phí tiền.",
    ]

    NEUTRAL_TEMPLATES = [
        "Sản phẩm bình thường, không có gì đặc biệt.",
        "Hàng tạm ổn, phù hợp với giá tiền.",
        "Chất lượng trung bình, không tệ không tốt.",
        "Giao hàng đúng hẹn, sản phẩm bình thường.",
        "Dùng được, không có gì để complain nhưng cũng không ấn tượng.",
        "Tạm ổn thôi, cũng được.",
        "Không có gì đặc biệt, bình thường như dự kiến.",
        "Sản phẩm đúng mô tả, không hơn không kém.",
    ]

    COMPLAINT_TEMPLATES = [
        "Yêu cầu hoàn tiền nhưng shop không phản hồi đã 5 ngày.",
        "Sản phẩm bị lỗi, đề nghị đổi hàng hoặc hoàn tiền ngay.",
        "Tôi đã liên hệ shop 3 lần nhưng không ai trả lời.",
        "Đặt hàng 2 tuần vẫn chưa giao, yêu cầu hủy đơn và hoàn tiền.",
        "Hàng giả, không giống ảnh, muốn khiếu nại và đòi lại tiền.",
        "Shop bán hàng không đúng mô tả, tôi cần được bồi thường.",
        "Hàng đến bị vỡ, yêu cầu shop chịu trách nhiệm.",
        "Tôi không thể chấp nhận chất lượng này, cần giải quyết ngay.",
        "Shipper giao sai địa chỉ, tôi chưa nhận được hàng, muốn khiếu nại.",
        "Hàng bị lỗi, shop nói sẽ đổi nhưng 1 tuần chưa thấy gì.",
        "Phẫn nộ vì đã thanh toán mà shop không giao hàng.",
        "Cần shop giải thích tại sao hàng khác hoàn toàn so với ảnh.",
    ]

    NON_COMPLAINT_TEMPLATES = [
        "Sản phẩm tốt, giao hàng nhanh.",
        "Hài lòng với đơn hàng này.",
        "Chất lượng ổn, sẽ mua lại.",
        "Bình thường, không có gì đặc biệt.",
        "Đóng gói cẩn thận, hàng đúng mô tả.",
        "Giao hàng hơi chậm nhưng hàng ổn.",
        "Sản phẩm không tệ, dùng tạm được.",
        "OK, phù hợp với giá tiền.",
    ]

    def generate_vsmec_like(self, n_samples: int, split: str) -> pd.DataFrame:
        """Tạo dữ liệu mô phỏng VSMEC (chỉ có nhãn sentiment)."""
        records = []
        templates = {
            0: self.POSITIVE_TEMPLATES,
            1: self.NEGATIVE_TEMPLATES,
            2: self.NEUTRAL_TEMPLATES,
        }
        # Tỉ lệ phân bổ: 40% positive, 40% negative, 20% neutral
        weights = [0.4, 0.4, 0.2]

        for i in range(n_samples):
            label = random.choices([0, 1, 2], weights=weights)[0]
            text = random.choice(templates[label])
            # Thêm biến thể nhỏ
            if random.random() < 0.3:
                text = text + " " + random.choice(["Cảm ơn shop!", "Recommend!", "Sẽ quay lại."])
            records.append({
                "text": text,
                "sentiment_label": label,
                "complaint_label": -1,  # Không có nhãn complaint
                "source": "synthetic_vsmec",
                "split": split,
            })
        return pd.DataFrame(records)

    def generate_viocd_like(self, n_samples: int, split: str) -> pd.DataFrame:
        """Tạo dữ liệu mô phỏng ViOCD (chỉ có nhãn complaint)."""
        records = []
        # Tỉ lệ: 30% complaint (class không cân bằng như thực tế)
        weights = [0.7, 0.3]

        for i in range(n_samples):
            label = random.choices([0, 1], weights=weights)[0]
            if label == 1:
                text = random.choice(self.COMPLAINT_TEMPLATES)
            else:
                text = random.choice(self.NON_COMPLAINT_TEMPLATES)
            records.append({
                "text": text,
                "sentiment_label": -1,  # Không có nhãn sentiment
                "complaint_label": label,
                "source": "synthetic_viocd",
                "split": split,
            })
        return pd.DataFrame(records)


# ============================================================
# DataAdapter - Adapter pattern cho từng dataset thật
# ============================================================
class VMSECAdapter:
    """
    Adapter cho UIT-VSMEC dataset.

    Format gốc VSMEC (dự kiến):
        sentence | emotion | sentiment (có thể khác nhau tùy phiên bản)

    Giả định file CSV với các cột: 'Sentence', 'Emotion'
    Mapping emotion → sentiment:
        Enjoyment → Positive, Anger/Sadness/Disgust/Fear → Negative, Others → Neutral
    """

    def load_and_adapt(self, file_path: str, split: str) -> pd.DataFrame:
        """Load VSMEC CSV và chuẩn hóa về schema chung."""
        if not os.path.exists(file_path):
            logger.warning(f"Không tìm thấy file VSMEC: {file_path}")
            return pd.DataFrame()

        df = pd.read_csv(file_path, encoding="utf-8")

        # Nếu file đã ở schema chuẩn (do download_real_data.py tạo ra)
        if "sentiment_label" in df.columns and "text" in df.columns:
            logger.info(f"VSMEC file đã ở schema chuẩn: {file_path}")
            df["split"] = split
            df["source"] = df.get("source", pd.Series(["vsmec"] * len(df)))
            df["complaint_label"] = df["complaint_label"].fillna(-1).astype(int)
            df["sentiment_label"] = df["sentiment_label"].fillna(-1).astype(int)
            return df[["text", "sentiment_label", "complaint_label", "source", "split"]]

        # Tự động detect tên cột theo format gốc
        text_col = next((c for c in df.columns if c.lower() in ["sentence", "text", "review"]), None)
        label_col = next((c for c in df.columns if c.lower() in ["emotion", "sentiment", "label"]), None)

        if not text_col or not label_col:
            logger.error(f"Không tìm thấy cột text/label trong VSMEC. Columns: {df.columns.tolist()}")
            return pd.DataFrame()

        adapted = pd.DataFrame()
        adapted["text"] = df[text_col].astype(str)
        adapted["sentiment_label"] = df[label_col].map(
            lambda x: SENTIMENT_LABEL_MAP.get(str(x), SENTIMENT_LABEL_MAP.get(x, 2))
        )
        adapted["complaint_label"] = -1  # VSMEC không có nhãn complaint
        adapted["source"] = "vsmec"
        adapted["split"] = split
        return adapted


class ViOCDAdapter:
    """
    Adapter cho UIT-ViOCD dataset.

    Format gốc ViOCD (dự kiến):
        review | label (0/1 hoặc "Complaint"/"Non-Complaint")

    Giả định file CSV với các cột: 'Review', 'Label'
    """

    def load_and_adapt(self, file_path: str, split: str) -> pd.DataFrame:
        """Load ViOCD CSV và chuẩn hóa về schema chung."""
        if not os.path.exists(file_path):
            logger.warning(f"Không tìm thấy file ViOCD: {file_path}")
            return pd.DataFrame()

        df = pd.read_csv(file_path, encoding="utf-8")

        # Nếu file đã ở schema chuẩn (do download_real_data.py tạo ra)
        if "complaint_label" in df.columns and "text" in df.columns:
            logger.info(f"ViOCD file đã ở schema chuẩn: {file_path}")
            df["split"] = split
            df["source"] = df.get("source", pd.Series(["viocd"] * len(df)))
            df["complaint_label"] = df["complaint_label"].fillna(-1).astype(int)
            df["sentiment_label"] = df["sentiment_label"].fillna(-1).astype(int)
            return df[["text", "sentiment_label", "complaint_label", "source", "split"]]

        # Tự động detect tên cột theo format gốc
        text_col = next((c for c in df.columns if c.lower() in ["review", "text", "sentence"]), None)
        label_col = next((c for c in df.columns if c.lower() in ["label", "complaint", "class"]), None)

        if not text_col or not label_col:
            logger.error(f"Không tìm thấy cột text/label trong ViOCD. Columns: {df.columns.tolist()}")
            return pd.DataFrame()

        adapted = pd.DataFrame()
        adapted["text"] = df[text_col].astype(str)
        adapted["complaint_label"] = df[label_col].map(
            lambda x: COMPLAINT_LABEL_MAP.get(str(x), COMPLAINT_LABEL_MAP.get(x, 0))
        )
        adapted["sentiment_label"] = -1  # ViOCD không có nhãn sentiment
        adapted["source"] = "viocd"
        adapted["split"] = split
        return adapted


# ============================================================
# DataPipeline - Orchestrator chính
# ============================================================
class DataPipeline:
    """
    Pipeline load, adapt, preprocess và lưu dữ liệu.
    """

    def __init__(self, config: dict):
        self.config = config
        self.cleaner = TextCleaner(
            use_word_segment=config.get("preprocessing", {}).get("word_segment", False),
            handle_emoji="remove",
            remove_repeated=True,
            handle_teencode=True,
            lowercase=True,
        )
        self.output_dir = Path(config.get("paths", {}).get("processed_data_dir", "data/processed"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> Dict[str, pd.DataFrame]:
        """
        Chạy toàn bộ pipeline và trả về dict {split: DataFrame}.
        """
        use_synthetic = self.config.get("data", {}).get("use_synthetic", True)

        if use_synthetic:
            logger.info("Sử dụng dữ liệu SYNTHETIC (để test pipeline).")
            logger.warning("⚠️  Giả định: Dữ liệu synthetic KHÔNG phải dataset thật!")
            dfs = self._load_synthetic()
        else:
            logger.info("Loading dữ liệu thật từ VSMEC và ViOCD...")
            dfs = self._load_real()

        # Preprocess
        logger.info("Đang tiền xử lý văn bản...")
        for split, df in dfs.items():
            df["cleaned_text"] = df["text"].apply(self.cleaner.clean)
            # Xóa samples quá ngắn sau xử lý
            before = len(df)
            df = df[df["cleaned_text"].notna()].reset_index(drop=True)
            after = len(df)
            logger.info(f"Split '{split}': {before} → {after} samples (xóa {before-after} quá ngắn)")
            dfs[split] = df

        # Save
        for split, df in dfs.items():
            out_path = self.output_dir / f"{split}.csv"
            df.to_csv(out_path, index=False, encoding="utf-8")
            logger.info(f"Đã lưu: {out_path} ({len(df)} samples)")

        # In thống kê
        self._print_stats(dfs)
        return dfs

    def _load_synthetic(self) -> Dict[str, pd.DataFrame]:
        """Load synthetic data cho cả 3 split."""
        gen = SyntheticDataGenerator()
        n = self.config.get("data", {}).get("synthetic_samples", 2000)
        n_train = int(n * 0.7)
        n_val = int(n * 0.15)
        n_test = n - n_train - n_val

        splits = {}
        for split, size in [("train", n_train), ("val", n_val), ("test", n_test)]:
            vsmec = gen.generate_vsmec_like(size, split)
            viocd = gen.generate_viocd_like(size // 2, split)  # ViOCD nhỏ hơn
            combined = pd.concat([vsmec, viocd], ignore_index=True)
            combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
            splits[split] = combined

        return splits

    def _load_real(self) -> Dict[str, pd.DataFrame]:
        """Load và adapt dataset thật."""
        vsmec_adapter = VMSECAdapter()
        viocd_adapter = ViOCDAdapter()
        data_cfg = self.config.get("data", {})

        splits = {}
        for split in ["train", "val", "test"]:
            vsmec_df = vsmec_adapter.load_and_adapt(data_cfg.get(f"vsmec_{split}", ""), split)
            viocd_df = viocd_adapter.load_and_adapt(data_cfg.get(f"viocd_{split}", ""), split)

            dfs_to_concat = [df for df in [vsmec_df, viocd_df] if len(df) > 0]
            if dfs_to_concat:
                combined = pd.concat(dfs_to_concat, ignore_index=True)
            else:
                logger.warning(f"Không load được dữ liệu thật cho split '{split}'. Fallback synthetic.")
                gen = SyntheticDataGenerator()
                vsmec_s = gen.generate_vsmec_like(500, split)
                viocd_s = gen.generate_viocd_like(250, split)
                combined = pd.concat([vsmec_s, viocd_s], ignore_index=True)

            combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
            splits[split] = combined

        return splits

    def _print_stats(self, dfs: Dict[str, pd.DataFrame]) -> None:
        """In thống kê phân bổ nhãn."""
        try:
            print("\n" + "=" * 60)
            print("THONG KE DU LIEU SAU XU LY")
            print("=" * 60)
        except (UnicodeEncodeError, Exception):
            pass
        label_names = {0: "Positive", 1: "Negative", 2: "Neutral"}
        complaint_names = {0: "No Complaint", 1: "Complaint"}

        for split, df in dfs.items():
            print(f"\n[{split.upper()}] - {len(df)} samples")
            sentiment_df = df[df["sentiment_label"] != -1]
            complaint_df = df[df["complaint_label"] != -1]

            print(f"  Sentiment ({len(sentiment_df)} samples):")
            for lbl, name in label_names.items():
                count = (sentiment_df["sentiment_label"] == lbl).sum()
                pct = count / len(sentiment_df) * 100 if len(sentiment_df) > 0 else 0
                print(f"    {name}: {count} ({pct:.1f}%)")

            print(f"  Complaint ({len(complaint_df)} samples):")
            for lbl, name in complaint_names.items():
                count = (complaint_df["complaint_label"] == lbl).sum()
                pct = count / len(complaint_df) * 100 if len(complaint_df) > 0 else 0
                print(f"    {name}: {count} ({pct:.1f}%)")
        print("=" * 60)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    random.seed(42)
    np.random.seed(42)

    # Load config
    config_path = Path(__file__).parent.parent.parent / "configs" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Chạy pipeline
    pipeline = DataPipeline(config)
    dfs = pipeline.run()

    print("\n✅ Data pipeline hoàn thành!")
    for split, df in dfs.items():
        print(f"  {split}: {len(df)} samples")
