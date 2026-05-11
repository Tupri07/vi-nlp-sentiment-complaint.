# %% [markdown]
# 📦 Dataset & DataLoader cho Multi-task Learning
## Vietnamese Sentiment & Complaint Detection

### 🎯 Chức năng
# Module này cung cấp các lớp **Dataset** và **DataLoader** để nạp dữ liệu cho bài toán multi-task:
# - **`VietnameseReviewDataset`**: Dataset tổng quát chứa cả 2 nhãn (sentiment + complaint) trong cùng 1 sample.
# - **`AlternatingDataLoader`**: Chiến lược huấn luyện luân phiên — mỗi batch lấy từ 1 task, giúp model học đều cả 2 task.

### ⚙️ Tham số chính
# | Tham số | Giá trị | Ý nghĩa |
# |---------|---------|---------|
# | `max_length` | 128 | Độ dài tối đa của sequence (token) |
# | `batch_size` | 8 (config) | Số mẫu mỗi batch |
# | `num_workers` | 2 | Số tiến trình con load dữ liệu song song |
# | `pin_memory` | True | Tăng tốc chuyển dữ liệu lên GPU |
# | `IGNORE_LABEL` | -1 | Giá trị mask cho mẫu không có nhãn |

### 🔬 Lý do Data Science

# **Tại sao cần AlternatingDataLoader?**
# - Dữ liệu đến từ **2 nguồn khác nhau**: VSMEC (chỉ có nhãn sentiment) và ViOCD (chỉ có nhãn complaint).
# - Nếu gộp chung (joint training), model sẽ bị **bias về task có nhiều dữ liệu hơn**.
# - Alternating strategy đảm bảo mỗi batch chỉ thuần 1 task → model học **đều đặn và ổn định** cho cả 2.

# **Tại sao max_length = 128?**
# - Đa số review thương mại điện tử tiếng Việt có độ dài < 100 từ.
# - Chọn 128 giúp **cân bằng** giữa độ chính xác (không cắt mất ngữ nghĩa) và tốc độ (token ngắn → inference nhanh hơn).

# **Tối ưu DataLoader (num_workers=2, pin_memory=True)**:
# - `num_workers=2`: 2 tiến trình con load dữ liệu song song, giảm thời gian chờ GPU.
# - `pin_memory=True`: Dữ liệu được khóa trong RAM, GPU có thể truy cập nhanh hơn qua DMA.
# → Tăng tốc data loading ~2x so với mặc định (num_workers=0).

# %% [markdown]
## 📥 Import thư viện

# %%
import torch
import numpy as np
import pandas as pd
import platform
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import Optional, List, Dict, Tuple, Iterator
import logging
import random

# Fix: num_workers=0 on Windows (spawn mode, not fork)
NUM_WORKERS = 0 if platform.system() == "Windows" else 2

logger = logging.getLogger(__name__)

# Label constant: -1 = không có nhãn cho task này
IGNORE_LABEL = -1


# %% [markdown]
## 🏗️ Lớp VietnameseReviewDataset
### Dataset tổng quát cho cả 2 tasks

# Mỗi sample có thể có:
# - **Cả 2 nhãn**: sentiment + complaint (joint evaluation)
# - **Chỉ 1 nhãn**: sentiment hoặc complaint (task còn lại = -1)

# Cơ chế **-1 masking**: Label -1 được giữ nguyên trong tensor.  
# Khi tính loss, model sẽ **bỏ qua** các sample có label = -1 cho task tương ứng.
# → Cho phép 2 dataset khác nguồn cùng được huấn luyện trên 1 model duy nhất!

# %%
class VietnameseReviewDataset(Dataset):
    """
    Dataset tổng quát cho Vietnamese review với cả 2 tasks.

    Mỗi sample có thể có:
        - Cả 2 nhãn: sentiment + complaint (joint training)
        - Chỉ 1 nhãn: sentiment OR complaint (-1 cho task còn lại)

    Args:
        df: DataFrame với columns: cleaned_text, sentiment_label, complaint_label
        tokenizer: HuggingFace tokenizer (AutoTokenizer)
        max_length: Max sequence length
        task_filter: "sentiment" / "complaint" / None (lấy tất cả)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 128,
        task_filter: Optional[str] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Filter theo task nếu cần
        if task_filter == "sentiment":
            df = df[df["sentiment_label"] != IGNORE_LABEL].copy()
        elif task_filter == "complaint":
            df = df[df["complaint_label"] != IGNORE_LABEL].copy()

        # Lấy text và labels
        text_col = "cleaned_text" if "cleaned_text" in df.columns else "text"
        self.texts = df[text_col].fillna("").tolist()
        self.sentiment_labels = df["sentiment_label"].fillna(IGNORE_LABEL).astype(int).tolist()
        self.complaint_labels = df["complaint_label"].fillna(IGNORE_LABEL).astype(int).tolist()

        logger.info(
            f"Dataset initialized: {len(self.texts)} samples | "
            f"Sentiment valid: {sum(1 for l in self.sentiment_labels if l != IGNORE_LABEL)} | "
            f"Complaint valid: {sum(1 for l in self.complaint_labels if l != IGNORE_LABEL)}"
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        if not text or pd.isna(text):
            text = "không rõ"

        # Tokenize: chuyển text → input_ids + attention_mask
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),             # (seq_len,)
            "attention_mask": encoding["attention_mask"].squeeze(0),   # (seq_len,)
            "sentiment_label": torch.tensor(self.sentiment_labels[idx], dtype=torch.long),
            "complaint_label": torch.tensor(self.complaint_labels[idx], dtype=torch.long),
        }

        # token_type_ids (không phải lúc nào cũng có với RoBERTa/PhoBERT)
        if "token_type_ids" in encoding:
            item["token_type_ids"] = encoding["token_type_ids"].squeeze(0)

        return item


# %% [markdown]
## 🔄 Lớp AlternatingDataLoader
### Chiến lược huấn luyện luân phiên

# Vấn đề: VSMEC (sentiment) và ViOCD (complaint) có kích thước khác nhau.  
# Nếu gộp chung, model sẽ **nghiêng về task có nhiều data hơn**.

# Giải pháp: **Alternating** — mỗi epoch luân phiên:
# ```
# [B1_vsmec, B1_viocd, B2_vsmec, B2_viocd, ...]
# ```

# **Oversampling**: Nếu 1 dataset nhỏ hơn, tự động lấy lại (oversample) để 2 task có số batch bằng nhau.

# %%
class AlternatingDataLoader:
    """
    Alternating batches strategy: luân phiên batch từ 2 dataset.

    Ưu điểm:
        - Tránh bias về 1 task do imbalance
        - Model thấy cả 2 task đều đặn trong mỗi epoch

    Nếu 1 dataset nhỏ hơn, dùng oversampling để cân bằng.

    Args:
        loader_sentiment: DataLoader cho VSMEC (sentiment)
        loader_complaint: DataLoader cho ViOCD (complaint)
        oversample: Nếu True, oversample dataset nhỏ hơn
    """

    def __init__(
        self,
        loader_sentiment: DataLoader,
        loader_complaint: DataLoader,
        oversample: bool = True,
    ):
        self.loader_sent = loader_sentiment
        self.loader_comp = loader_complaint
        self.oversample = oversample

    def __iter__(self) -> Iterator[Dict]:
        """Yield batch luân phiên từ 2 loader. Dừng khi loader dài nhất cạn."""
        iter_sent = iter(self.loader_sent)
        iter_comp = iter(self.loader_comp)
        n_steps = self.__len__()

        for _ in range(n_steps // 2):
            # 1. Sentiment batch
            try:
                batch = next(iter_sent)
            except StopIteration:
                if self.oversample:
                    iter_sent = iter(self.loader_sent)
                    batch = next(iter_sent)
                else:
                    batch = None

            if batch:
                batch["source"] = "sentiment"
                yield batch

            # 2. Complaint batch
            try:
                batch = next(iter_comp)
            except StopIteration:
                if self.oversample:
                    iter_comp = iter(self.loader_comp)
                    batch = next(iter_comp)
                else:
                    batch = None

            if batch:
                batch["source"] = "complaint"
                yield batch

    def __len__(self) -> int:
        """Số bước mỗi epoch = 2 * max(len_sent, len_comp)."""
        return max(len(self.loader_sent), len(self.loader_comp)) * 2


# %% [markdown]
## 🏭 Hàm tiện ích: create_dataloaders
### Tự động tạo DataLoaders theo strategy

# Xử lý 2 strategy:
# 1. **alternating** (mặc định): Dùng AlternatingDataLoader cho train, joint loader cho val/test.
# 2. **joint**: Gộp chung cả 2 task vào 1 loader duy nhất.

# **Tối ưu hiệu năng**:
# - `num_workers=2`: Load dữ liệu song song với 2 tiến trình con.
# - `pin_memory=True`: Tăng tốc truyền dữ liệu lên GPU.

# %%
def create_dataloaders(
    dfs: Dict[str, pd.DataFrame],
    tokenizer,
    config: dict,
    strategy: str = "alternating",
) -> Dict:
    """
    Tạo DataLoaders theo strategy.

    Args:
        dfs: dict {split: DataFrame}
        tokenizer: HuggingFace tokenizer
        config: training config
        strategy: "alternating" hoặc "joint"

    Returns:
        Dict chứa dataloaders cho train/val/test
    """
    batch_size = config.get("training", {}).get("batch_size", 16)
    max_len = config.get("preprocessing", {}).get("max_len", 128)

    loaders = {}

    for split in ["train", "val", "test"]:
        if split not in dfs:
            continue

        df = dfs[split]
        is_train = (split == "train")

        if strategy == "alternating" and is_train:
            # Tách thành 2 dataset theo source
            df_sent = df[df["sentiment_label"] != IGNORE_LABEL].copy()
            df_comp = df[df["complaint_label"] != IGNORE_LABEL].copy()

            dataset_sent = VietnameseReviewDataset(df_sent, tokenizer, max_len, task_filter="sentiment")
            dataset_comp = VietnameseReviewDataset(df_comp, tokenizer, max_len, task_filter="complaint")

            loader_sent = DataLoader(
                dataset_sent,
                batch_size=batch_size,
                shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )
            loader_comp = DataLoader(
                dataset_comp,
                batch_size=batch_size,
                shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )

            loaders["train"] = AlternatingDataLoader(loader_sent, loader_comp, oversample=True)
            logger.info(f"Train: Alternating loader | VSMEC={len(df_sent)} | ViOCD={len(df_comp)}")

        else:
            # Joint dataset (val/test hoặc joint strategy)
            dataset = VietnameseReviewDataset(df, tokenizer, max_len)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=NUM_WORKERS,
                pin_memory=True,
            )
            loaders[split] = loader
            logger.info(f"{split}: Joint loader | {len(df)} samples")

    return loaders


# %% [markdown]
## 🧩 Hàm Collate tùy chỉnh
### Xử lý padding cho mixed batches

# Khi AlternatingDataLoader yield batch, mỗi batch có thể chứa key `"source"` để đánh dấu task gốc.  
# Hàm collate đảm bảo các tensor được stack đúng cách.

# %%
def custom_collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate function để handle các batch có thể thiếu keys."""
    result = {}
    keys = batch[0].keys()
    for key in keys:
        if key == "source":
            result[key] = [item[key] for item in batch]
        else:
            result[key] = torch.stack([item[key] for item in batch])
    return result


# %% [markdown]
## 🧪 Quick Test
### Chạy thử để kiểm tra module hoạt động đúng

# %%
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Dummy data
    data = {
        "cleaned_text": [
            "sản phẩm rất tốt giao hàng nhanh",
            "hàng tệ không như mô tả thất vọng",
            "yêu cầu hoàn tiền nhưng shop không phản hồi",
            "bình thường không đặc biệt",
        ] * 10,
        "sentiment_label": [0, 1, -1, 2] * 10,
        "complaint_label": [-1, -1, 1, 0] * 10,
        "source": ["vsmec", "vsmec", "viocd", "vsmec"] * 10,
    }
    df = pd.DataFrame(data)

    # Test với tokenizer đơn giản (nếu không có internet dùng bert-base)
    try:
        tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
        dataset = VietnameseReviewDataset(df, tokenizer, max_length=64)

        print(f"Dataset size: {len(dataset)}")
        sample = dataset[0]
        print(f"Sample keys: {list(sample.keys())}")
        print(f"input_ids shape: {sample['input_ids'].shape}")
        print(f"sentiment_label: {sample['sentiment_label']}")
        print(f"complaint_label: {sample['complaint_label']}")

        # Test DataLoader
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        batch = next(iter(loader))
        print(f"\nBatch shapes:")
        for k, v in batch.items():
            print(f"  {k}: {v.shape}")

    except Exception as e:
        print(f"Lỗi test: {e}")
        print("Cần internet để download tokenizer.")
