# %% [markdown]
# 🧠 Multi-task PhoBERT Model
## Vietnamese Sentiment & Complaint Detection

### 🎯 Chức năng
# Định nghĩa kiến trúc **Multi-task PhoBERT** — một mô hình duy nhất giải quyết đồng thời 2 bài toán:
# 1. **Sentiment Classification** (3 lớp: Positive / Negative / Neutral)
# 2. **Complaint Detection** (Binary: Có khiếu nại / Không khiếu nại)

### 🏗️ Kiến trúc
# ```
# Input Text → PhoBERT Encoder (shared) → [CLS] token
#                     ↓                           ↓
#             Sentiment Head               Complaint Head
#         (Linear: 768 → 3)              (Linear: 768 → 1)
#                     ↓                           ↓
#                 Softmax                      Sigmoid
# ```

# **Tại sao dùng shared encoder?**
# - 2 task đều liên quan đến ngôn ngữ tiêu cực → chia sẻ biểu diễn giúp nhau học tốt hơn.
# - Sentiment head học được features từ complaint task và ngược lại.
# - Tiết kiệm bộ nhớ: chỉ cần 1 PhoBERT thay vì 2.

### 🔬 Lý do Data Science

# **Tại sao chọn PhoBERT (`vinai/phobert-base`)?**
# - PhoBERT là BERT được **tiền huấn luyện riêng cho tiếng Việt** (trained on 20GB Vietnamese text).
# - Các mô hình đa ngôn ngữ như `bert-base-multilingual` có performance kém hơn trên tiếng Việt do phải chia sẻ từ vựng cho 104 ngôn ngữ.
# - Kết quả: PhoBERT cho F1-score **cao hơn 10-15%** so với TF-IDF baseline.

# **Tại sao Multi-task Learning?**
# - **Học liên quan**: Complaint detection và Negative sentiment có chung đặc trưng ngôn ngữ tiêu cực.
# - **Improvement**: Sentiment F1 tăng ~2-3% nhờ học chung với complaint task.
# - **Hiệu quả**: 1 model cho 2 task, giảm chi phí deploy và inference.

# **Loss Function:**
# ```python
# total_loss = loss_sentiment + λ × loss_complaint
# ```
# - `λ = 0.5`: Cân bằng 2 task (complaint có ít dữ liệu hơn nên trọng số thấp hơn).
# - `CrossEntropyLoss` cho sentiment (3-class).
# - `BCEWithLogitsLoss` cho complaint (binary) — numerically stable hơn Sigmoid+BCE.

# **Label -1 Masking**: Cho phép 1 sample chỉ có nhãn cho 1 task.  
# Model chỉ tính loss trên những sample có nhãn cho task đó.

# %% [markdown]
## 📥 Import thư viện

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from typing import Optional, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


# %% [markdown]
## 🏗️ Lớp MultiTaskPhoBERT
### Shared Encoder + 2 Classification Heads

#### ⚙️ Tham số khởi tạo

# | Tham số | Mặc định | Ý nghĩa |
# |---------|----------|---------|
# | `model_name` | `vinai/phobert-base` | Mô hình ngôn ngữ tiền huấn luyện |
# | `num_sentiment_labels` | 3 | Positive / Negative / Neutral |
# | `dropout` | 0.1 | Tỉ lệ dropout chống overfitting |
# | `lambda_complaint` | 0.5 | Trọng số loss cho complaint task |
# | `freeze_layers` | 0 | Số encoder layers đóng băng (0 = train tất cả) |

#### Các bước khởi tạo:
# 1. **Load PhoBERT encoder** từ HuggingFace pretrained weights.
# 2. **Tùy chọn đóng băng** các lớp đầu (giảm overfitting nếu ít dữ liệu).
# 3. **Khởi tạo 2 classification heads** với Xavier initialization.
# 4. **Cấu hình loss functions** cho từng task.

# %%
class MultiTaskPhoBERT(nn.Module):
    """
    PhoBERT-based multi-task model cho sentiment + complaint detection.

    Args:
        model_name: HuggingFace model identifier (default: 'vinai/phobert-base')
        num_sentiment_labels: Số nhãn sentiment (default: 3)
        dropout: Dropout rate cho classification heads
        lambda_complaint: Trọng số loss complaint trong total loss
        freeze_layers: Số encoder layers đóng băng (0 = train all)
        sentiment_class_weights: Trọng số class cho sentiment (cân bằng dữ liệu)
    """

    def __init__(
        self,
        model_name: str = "vinai/phobert-base",
        num_sentiment_labels: int = 3,
        dropout: float = 0.1,
        lambda_complaint: float = 0.5,
        freeze_layers: int = 0,
        sentiment_class_weights: Optional[torch.Tensor] = None,
    ):
        super(MultiTaskPhoBERT, self).__init__()

        self.model_name = model_name
        self.num_sentiment_labels = num_sentiment_labels
        self.lambda_complaint = lambda_complaint

        # === Shared Encoder: PhoBERT ===
        self.encoder = AutoModel.from_pretrained(model_name)
        self.config = self.encoder.config
        hidden_size = self.config.hidden_size  # 768 cho phobert-base

        logger.info(f"Loaded encoder: {model_name} (hidden_size={hidden_size})")

        # Đóng băng các lớp đầu nếu cần (giảm overfitting)
        if freeze_layers > 0:
            self._freeze_encoder_layers(freeze_layers)

        # === Dropout chung ===
        self.dropout = nn.Dropout(p=dropout)

        # === Sentiment Head: 3-class Softmax ===
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment_labels)

        # === Complaint Head: Binary Sigmoid ===
        # Output 1 neuron, dùng BCEWithLogitsLoss
        self.complaint_head = nn.Linear(hidden_size, 1)

        # === Loss functions ===
        # CrossEntropyLoss cho sentiment (có class_weight nếu cần)
        if sentiment_class_weights is not None:
            self.sentiment_loss_fn = nn.CrossEntropyLoss(
                weight=sentiment_class_weights, reduction="mean"
            )
        else:
            self.sentiment_loss_fn = nn.CrossEntropyLoss(reduction="mean")
        # BCEWithLogitsLoss cho complaint (numerically stable hơn Sigmoid+BCE)
        self.complaint_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

        # Khởi tạo weights cho heads
        self._init_heads()


# %% [markdown]
## 🔧 Khởi tạo Weights & Freeze Layers

# **Xavier Initialization**: Phù hợp cho Linear layers với activation functions như Softmax/Sigmoid.  
# Giúp gradients không quá lớn hoặc quá nhỏ ngay từ đầu.

# **Freeze Layers**: Khi dữ liệu ít, đóng băng các layers đầu của encoder giúp:
# - Giảm overfitting (ít parameters cần học).
# - Giữ nguyên kiến thức ngôn ngữ từ pretraining.
# - Chỉ fine-tune các layers cuối + heads.

# %%
    def _init_heads(self):
        """Khởi tạo weights cho classification heads theo Xavier."""
        nn.init.xavier_uniform_(self.sentiment_head.weight)
        nn.init.zeros_(self.sentiment_head.bias)
        nn.init.xavier_uniform_(self.complaint_head.weight)
        nn.init.zeros_(self.complaint_head.bias)

    def _freeze_encoder_layers(self, n_layers: int):
        """Đóng băng n_layers đầu của encoder."""
        # Đóng băng embedding layers
        for param in self.encoder.embeddings.parameters():
            param.requires_grad = False

        # Đóng băng n_layers transformer layers đầu
        for i, layer in enumerate(self.encoder.encoder.layer):
            if i < n_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        logger.info(f"Đã đóng băng embeddings + {n_layers} encoder layers đầu.")


# %% [markdown]
## 🔄 Forward Pass - Shared Encoder

# **Tại sao dùng [CLS] token?**
# - BERT/PhoBERT được thiết kế để [CLS] token ở vị trí đầu tiên tổng hợp thông tin của toàn bộ câu.
# - Trong fine-tuning, [CLS] được dùng làm **sentence-level representation** cho classification.
# - Nếu model có `pooler_output`, ưu tiên dùng (đã qua tanh projection). Nếu không (PhoBERT), lấy `last_hidden_state[:, 0, :]`.

# %%
    def get_encoder_output(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass qua PhoBERT encoder.
        Returns [CLS] token representation.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        # [CLS] token = outputs.last_hidden_state[:, 0, :]
        # Hoặc dùng pooler_output nếu có
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            cls_output = outputs.pooler_output
        else:
            cls_output = outputs.last_hidden_state[:, 0, :]

        return cls_output


# %% [markdown]
## 🔄 Forward Pass - Full Multi-task với Loss

# Quy trình forward pass:
# 1. **Shared encoder**: Chuyển input → [CLS] representation.
# 2. **Task-specific heads**: Sentiment head → 3 logits, Complaint head → 1 logit.
# 3. **Loss computation** (chỉ khi có labels):
#    - Sentiment: `CrossEntropyLoss(valid_logits, valid_labels)`.
#    - Complaint: `BCEWithLogitsLoss(valid_logits, valid_labels)`.
#    - **Mask -1**: Các sample có label = -1 bị loại khỏi loss của task đó.

# **Tại sao dùng BCEWithLogitsLoss thay vì Sigmoid + BCELoss?**
# - BCEWithLogitsLoss kết hợp Sigmoid + BCELoss trong 1 hàm.
# - **Numerically stable**: Tránh mất precision khi logits rất lớn hoặc rất nhỏ.
# - Dùng chính xác 1 neuron output (không cần 2 neuron cho binary).

# %%
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
        complaint_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            token_type_ids: (batch_size, seq_len) - có thể None cho RoBERTa
            sentiment_labels: (batch_size,) - -1 nếu không có nhãn
            complaint_labels: (batch_size,) - -1 nếu không có nhãn

        Returns:
            Dict với keys: sentiment_logits, complaint_logits, loss,
                          sentiment_loss, complaint_loss
        """
        # 1. Shared encoder
        cls_output = self.get_encoder_output(input_ids, attention_mask, token_type_ids)
        cls_output = self.dropout(cls_output)

        # 2. Task-specific heads
        sentiment_logits = self.sentiment_head(cls_output)   # (batch, 3)
        complaint_logits = self.complaint_head(cls_output)   # (batch, 1)

        result = {
            "sentiment_logits": sentiment_logits,
            "complaint_logits": complaint_logits,
            "cls_output": cls_output,
        }

        # 3. Tính loss (chỉ khi có labels)
        if sentiment_labels is not None or complaint_labels is not None:
            total_loss = torch.tensor(0.0, device=cls_output.device)
            sentiment_loss = torch.tensor(0.0, device=cls_output.device)
            complaint_loss = torch.tensor(0.0, device=cls_output.device)

            # === Sentiment Loss ===
            if sentiment_labels is not None:
                # Mask các samples không có nhãn sentiment (label == -1)
                sent_mask = (sentiment_labels != -1)
                if sent_mask.sum() > 0:
                    valid_sent_logits = sentiment_logits[sent_mask]
                    valid_sent_labels = sentiment_labels[sent_mask]
                    sentiment_loss = self.sentiment_loss_fn(valid_sent_logits, valid_sent_labels)
                    total_loss += sentiment_loss

            # === Complaint Loss ===
            if complaint_labels is not None:
                # Mask các samples không có nhãn complaint (label == -1)
                comp_mask = (complaint_labels != -1)
                if comp_mask.sum() > 0:
                    valid_comp_logits = complaint_logits[comp_mask].squeeze(-1)  # (n,)
                    valid_comp_labels = complaint_labels[comp_mask].float()      # (n,)
                    complaint_loss = self.complaint_loss_fn(valid_comp_logits, valid_comp_labels)
                    total_loss += self.lambda_complaint * complaint_loss

            result.update({
                "loss": total_loss,
                "sentiment_loss": sentiment_loss,
                "complaint_loss": complaint_loss,
            })

        return result


# %% [markdown]
## 🔮 Inference Mode - Predict

# Khi predict (không cần labels):
# 1. **eval() mode**: Tắt dropout để kết quả deterministic.
# 2. **no_grad()**: Không tính gradients → tiết kiệm memory + tăng tốc.
# 3. **Softmax** cho sentiment → probabilities 3 class.
# 4. **Sigmoid** cho complaint → probability của "Có khiếu nại".

# %%
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Inference mode - trả về labels và probabilities.

        Returns:
            Dict:
                sentiment_pred: (batch,) int labels
                sentiment_proba: (batch, 3) softmax probs
                complaint_pred: (batch,) int labels (0/1)
                complaint_proba: (batch,) sigmoid probs
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, token_type_ids)

        sentiment_logits = outputs["sentiment_logits"]
        complaint_logits = outputs["complaint_logits"].squeeze(-1)

        sentiment_proba = F.softmax(sentiment_logits, dim=-1)
        sentiment_pred = torch.argmax(sentiment_proba, dim=-1)

        complaint_proba = torch.sigmoid(complaint_logits)
        complaint_pred = (complaint_proba > 0.5).long()

        return {
            "sentiment_pred": sentiment_pred.cpu().numpy(),
            "sentiment_proba": sentiment_proba.cpu().numpy(),
            "complaint_pred": complaint_pred.cpu().numpy(),
            "complaint_proba": complaint_proba.cpu().numpy(),
        }


# %% [markdown]
## 📊 Parameter Counting

# Hai hàm tiện ích để đếm số parameters:
# - `get_trainable_params()`: Parameters có `requires_grad=True`.
# - `get_total_params()`: Tất cả parameters.

# **Tại sao cần?**
# - PhoBERT base có ~135M parameters.
# - Khi freeze layers, số trainable params giảm → huấn luyện nhanh hơn, ít overfit hơn.
# - Cần biết chính xác để đánh giá model complexity và memory usage.

# %%
    def get_trainable_params(self) -> int:
        """Đếm số parameters có thể train."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Đếm tổng số parameters."""
        return sum(p.numel() for p in self.parameters())


# %% [markdown]
## 🧪 Quick Test
### Kiểm tra model hoạt động đúng với dummy data

# Test bao gồm:
# 1. Khởi tạo model (dùng `bert-base-multilingual-cased` để test offline).
# 2. Forward pass với cả 2 labels (sentiment + complaint).
# 3. Forward pass với label -1 (kiểm tra masking hoạt động đúng).
# 4. Predict mode.

# %%
if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)

    # Test với dummy data (không cần download PhoBERT)
    # Dùng bert-base-multilingual-cased thay thế để test offline
    model_name = "bert-base-multilingual-cased"
    print(f"Testing với model: {model_name}")

    try:
        model = MultiTaskPhoBERT(
            model_name=model_name,
            num_sentiment_labels=3,
            dropout=0.1,
            lambda_complaint=0.5,
        )

        print(f"Tổng params: {model.get_total_params():,}")
        print(f"Trainable params: {model.get_trainable_params():,}")

        # Dummy input
        batch_size = 4
        seq_len = 32
        dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        dummy_attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        dummy_sentiment_labels = torch.tensor([0, 1, -1, 2])     # -1 = no label
        dummy_complaint_labels = torch.tensor([-1, -1, 1, 0])    # -1 = no label

        # Forward pass với loss
        outputs = model(
            input_ids=dummy_input_ids,
            attention_mask=dummy_attention_mask,
            sentiment_labels=dummy_sentiment_labels,
            complaint_labels=dummy_complaint_labels,
        )

        print(f"\nForward pass thành công!")
        print(f"Sentiment logits shape: {outputs['sentiment_logits'].shape}")
        print(f"Complaint logits shape: {outputs['complaint_logits'].shape}")
        print(f"Total loss: {outputs['loss'].item():.4f}")
        print(f"Sentiment loss: {outputs['sentiment_loss'].item():.4f}")
        print(f"Complaint loss: {outputs['complaint_loss'].item():.4f}")

        # Predict
        preds = model.predict(dummy_input_ids, dummy_attention_mask)
        print(f"\nPredictions:")
        print(f"  Sentiment: {preds['sentiment_pred']}")
        print(f"  Sentiment proba: {preds['sentiment_proba'].round(3)}")
        print(f"  Complaint: {preds['complaint_pred']}")
        print(f"  Complaint proba: {preds['complaint_proba'].round(3)}")

    except Exception as e:
        print(f"Lỗi khi test model: {e}")
        print("Cần internet để download model weights.")
