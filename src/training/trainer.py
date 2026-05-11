# %% [markdown]
# 🏋️ Training Loop - Multi-task PhoBERT
## Vietnamese Sentiment & Complaint Detection

### 🎯 Chức năng
# Module huấn luyện chính cho Multi-task PhoBERT model. Cung cấp:
# - **Training loop** với alternating batch strategy.
# - **Gradient accumulation** để mô phỏng batch size lớn hơn.
# - **Mixed precision (FP16)** để tăng tốc trên GPU.
# - **Learning rate scheduler** (linear warmup / cosine).
# - **Early stopping** dựa trên Macro-F1 validation.
# - **Checkpoint saving/resume**.
# - **Đánh giá cuối cùng** trên test set.

### 🔬 Lý do Data Science

# **Tại sao dùng Alternating Training Strategy?**
# - Dữ liệu đến từ 2 nguồn riêng biệt: VSMEC (sentiment) và ViOCD (complaint).
# - Nếu gộp chung, model sẽ **bias** về task có nhiều mẫu hơn.
# - Alternating: mỗi batch chỉ thuần 1 task → model học **đều** cho cả 2.

# **Gradient Accumulation (steps=4):**
# - Batch size thực tế = 8 × 4 = 32.
# - Gradient accumulation cho phép mô phỏng batch size lớn trên GPU có VRAM thấp.
# - Quan trọng: Chỉ `scheduler.step()` khi optimizer step (sau accumulation), không phải mỗi batch.

# **Class Weight cho Sentiment (Neutral boosted 1.5x):**
# - Dữ liệu sentiment bị **mất cân bằng**: Neutral ít hơn Positive/Negative.
# - Weighted CrossEntropyLoss: class ít → weight cao → model không bỏ qua class thiểu số.
# - Neutral được boost thêm 1.5× để cải thiện F1.

# **Early Stopping:**
# - Dừng training khi Macro-F1 validation không cải thiện sau 2 epochs.
# - Tránh overfitting: không lãng phí epochs khi model đã hội tụ.
# - Metric chính: `macro_f1_sentiment` (sentiment khó hơn complaint).

# **Mixed Precision (FP16):**
# - Tăng tốc training ~1.5-2× trên GPU.
# - Giảm memory usage ~50%.
# - Dùng `GradScaler` để tránh underflow gradients.

# %% [markdown]
## 📥 Import thư viện & Cấu hình

# %%
import sys
import os
import yaml
import json
import logging
import argparse
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

# Thêm src vào path để import được các module khác
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.multitask_phobert import MultiTaskPhoBERT
from models.dataset import create_dataloaders, VietnameseReviewDataset
from evaluation.evaluator import compute_metrics

logger = logging.getLogger(__name__)


# %% [markdown]
## 🌱 Seed & Early Stopping

# **Seed cố định (seed=42):**
# - Đảm bảo kết quả **tái lập được** (reproducible).
# - Random seed cho Python, NumPy, PyTorch, CUDA.
# - `cudnn.deterministic = True`: Đảm bảo thuật toán GPU deterministic.

# **EarlyStopping:**
# - Monitoring: Macro-F1 trên validation set.
# - Patience: 2 epochs không cải thiện → dừng.
# - `min_delta = 0.001`: Ngưỡng cải thiện tối thiểu (tránh dừng vì nhiễu).

# %%
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class EarlyStopping:
    """Early stopping dựa trên Macro-F1 trên validation set."""

    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        """
        Returns True nếu nên dừng training.
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            logger.info(f"EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# %% [markdown]
## 🏗️ Lớp MultiTaskTrainer (Phần 1 - Khởi tạo)

### ⚙️ Tham số cấu hình

# | Tham số | Giá trị (config) | Ý nghĩa |
# |---------|-----------------|---------|
# | `epochs` | 10 | Số epoch tối đa |
# | `learning_rate` | 2e-5 | Learning rate cho encoder |
# | `weight_decay` | 0.01 | L2 regularization |
# | `warmup_ratio` | 0.1 | 10% steps đầu warmup |
# | `max_grad_norm` | 1.0 | Gradient clipping |
# | `lambda_complaint` | 0.5 | Trọng số loss complaint |
# | `gradient_accumulation_steps` | 4 | Accumulate gradients |
# | `batch_size` | 8 | Batch size mỗi lần forward |
# | `use_fp16` | true | Mixed precision (nếu GPU) |

# **Optimizer thiết kế riêng:**
# - Encoder: `lr = 2e-5` (học chậm, giữ nguyên kiến thức pretrained).
# - Heads: `lr × 10 = 2e-4` (học nhanh, vì heads được khởi tạo ngẫu nhiên).

# %%
class MultiTaskTrainer:
    """
    Trainer cho MultiTaskPhoBERT model.

    Training strategy: Alternating batches từ 2 dataset.
    Val/Test: Joint evaluation trên cả 2 tasks.
    """

    def __init__(self, config: dict, device: str = None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Device: {self.device}")

        train_cfg = config.get("training", {})
        phobert_cfg = config.get("phobert", {})
        paths = config.get("paths", {})

        # Hyperparameters
        self.epochs = train_cfg.get("epochs", 10)
        self.lr = train_cfg.get("learning_rate", 2e-5)
        self.weight_decay = train_cfg.get("weight_decay", 0.01)
        self.warmup_ratio = train_cfg.get("warmup_ratio", 0.1)
        self.max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
        self.lambda_complaint = train_cfg.get("lambda_complaint", 0.5)
        self.grad_accum_steps = train_cfg.get("gradient_accumulation_steps", 2)
        self.use_fp16 = train_cfg.get("use_fp16", False) and torch.cuda.is_available()
        self.strategy = train_cfg.get("training_strategy", "alternating")
        self.early_stop_patience = train_cfg.get("early_stopping_patience", 3)
        self.early_stop_metric = train_cfg.get("early_stopping_metric", "macro_f1_sentiment")
        self.seed = train_cfg.get("seed", 42)
        self.start_epoch = 0

        # Paths
        self.checkpoint_dir = Path(paths.get("checkpoint_dir", "checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Model config
        self.model_name = phobert_cfg.get("model_name", "vinai/phobert-base")
        self.dropout = phobert_cfg.get("dropout", 0.1)
        self.freeze_layers = phobert_cfg.get("freeze_base_layers", 0)

        # FP16 scaler
        self.scaler = GradScaler() if self.use_fp16 else None

        # History
        self.history = {"train": [], "val": []}

        set_seed(self.seed)


# %% [markdown]
## 🏗️ MultiTaskTrainer (Phần 2 - Setup)
### Khởi tạo model, tokenizer, dataloaders, optimizer, scheduler

# **Tính toán class weights cho Sentiment:**
# - Đếm số lượng mẫu mỗi class.
# - Weight nghịch đảo với tần suất: class ít → weight cao.
# - Neutral (class 2) được boost thêm 1.5×.

# **Differential Learning Rates:**
# - Encoder: `lr = 2e-5` — fine-tune nhẹ nhàng.
# - Heads: `lr = 2e-4` — học nhanh từ đầu.
# - Giúp cân bằng: encoder giữ knowledge, heads thích nghi với task mới.

# **Scheduler:**
# - Linear warmup: 10% steps đầu tăng dần LR từ 0 → `lr`.
# - Linear decay: giảm dần về 0 ở steps cuối.
# - Cosine scheduler cũng available (option trong config).

# %%
    def setup(self, dfs: Dict[str, pd.DataFrame]) -> None:
        """Khởi tạo model, tokenizer, dataloaders, optimizer, scheduler."""
        # === Tokenizer ===
        logger.info(f"Loading tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # === Calculate Sentiment Class Weights ===
        train_df = dfs["train"]
        sent_labels = train_df[train_df["sentiment_label"] != -1]["sentiment_label"]
        sentiment_class_weights = None
        if len(sent_labels) > 0:
            counts = sent_labels.value_counts().sort_index().to_dict()
            total_samples = len(sent_labels)
            num_classes = 3
            weights = []
            for i in range(num_classes):
                count = counts.get(i, 1)  # Avoid division by zero
                # Inverse class frequency
                weight = total_samples / (num_classes * count)
                # Boost Neutral class (class 2) specifically
                if i == 2:
                    weight *= 1.5
                weights.append(weight)
            sentiment_class_weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
            logger.info(f"Sentiment class weights (boosted Neutral): {sentiment_class_weights.cpu().numpy().round(3)}")

        # === Model ===
        logger.info(f"Loading model: {self.model_name}")
        self.model = MultiTaskPhoBERT(
            model_name=self.model_name,
            num_sentiment_labels=3,
            dropout=self.dropout,
            lambda_complaint=self.lambda_complaint,
            freeze_layers=self.freeze_layers,
            sentiment_class_weights=sentiment_class_weights,
        ).to(self.device)

        logger.info(f"Model params: {self.model.get_trainable_params():,} trainable / {self.model.get_total_params():,} total")

        # === DataLoaders ===
        self.loaders = create_dataloaders(dfs, self.tokenizer, self.config, self.strategy)

        # Ước tính số steps/epoch cho scheduler
        n_train_steps = len(self.loaders["train"]) // self.grad_accum_steps
        total_steps = n_train_steps * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)

        # === Optimizer ===
        # Differential learning rates: encoder chậm, heads nhanh
        encoder_params = list(self.model.encoder.parameters())
        head_params = (
            list(self.model.sentiment_head.parameters()) +
            list(self.model.complaint_head.parameters())
        )

        self.optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": self.lr},
                {"params": head_params, "lr": self.lr * 10},  # Heads học nhanh hơn 10x
            ],
            weight_decay=self.weight_decay,
        )

        # === Scheduler ===
        scheduler_type = self.config.get("training", {}).get("scheduler", "linear_warmup")
        if scheduler_type == "cosine":
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer, warmup_steps, total_steps
            )
        else:
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer, warmup_steps, total_steps
            )

        logger.info(f"Total training steps: {total_steps} | Warmup: {warmup_steps}")

        # === Early Stopping ===
        self.early_stopping = EarlyStopping(patience=self.early_stop_patience)
        self.best_val_metric = 0.0
        self.best_checkpoint_path = None


# %% [markdown]
## 💾 Load Checkpoint để Resume Training

# **weights_only=True** (Bảo mật):
# - 🔒 Chỉ load weights tensor, không load pickle objects tùy ý.
# - Ngăn chặn RCE (Remote Code Execution) từ checkpoint độc hại.
# - Fallback an toàn nếu PyTorch version cũ không hỗ trợ.

# %%
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load checkpoint to resume training."""
        if not Path(checkpoint_path).exists():
            logger.error(f"Checkpoint not found: {checkpoint_path}")
            return

        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        # 🔒 weights_only=True để tránh RCE từ checkpoint độc hại (PyTorch >= 2.0)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:
            # Fallback cho PyTorch version cũ không hỗ trợ weights_only
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = checkpoint["epoch"] + 1

        # Khôi phục class weights nếu có trong checkpoint
        if "sentiment_class_weights" in checkpoint and checkpoint["sentiment_class_weights"] is not None:
            weights = torch.tensor(checkpoint["sentiment_class_weights"], dtype=torch.float32).to(self.device)
            self.model.sentiment_loss_fn = torch.nn.CrossEntropyLoss(weight=weights, reduction="mean")
            logger.info(f"Restored sentiment class weights: {weights.cpu().numpy().round(3)}")

        if "metrics" in checkpoint:
            self.best_val_metric = checkpoint["metrics"].get(self.early_stop_metric, 0.0)

        logger.info(f"Resumed from epoch {self.start_epoch}. Best metric so far: {self.best_val_metric:.4f}")


# %% [markdown]
## 🎯 Train 1 Epoch

### Quy trình mỗi epoch:
# 1. **Zero gradients** → **Forward** → **Loss backward** (FP16 nếu có).
# 2. **Gradient accumulation**: Cộng dồn gradients qua `grad_accum_steps` batches.
# 3. **Gradient clipping**: `max_grad_norm = 1.0` để tránh exploding gradients.
# 4. **Optimizer step** + **Scheduler step** (chỉ sau accumulation).
# 5. **Logging**: Loss (total, sentiment, complaint), LR, gradient norm, time.

### Tối ưu quan trọng:
# - ✅ **Không có** `time.sleep(1.0)` — tiết kiệm ~2-3 giờ training.
# - ✅ `scheduler.step()` chỉ gọi khi optimizer step (đúng design).
# - ✅ Log gradient norm để debug training instability.

# %%
    def train_epoch(self, epoch: int) -> Dict:
        """Train 1 epoch, trả về dict metrics."""
        self.model.train()
        total_loss = 0.0
        sent_loss_sum = 0.0
        comp_loss_sum = 0.0
        n_batches = 0
        grad_norm_sum = 0.0
        n_opt_steps = 0
        epoch_start_time = time.time()

        loader = self.loaders["train"]
        self.optimizer.zero_grad()

        progress_bar = tqdm(loader, desc=f"Epoch {epoch+1} [TRAIN]", leave=False)

        for step, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            sentiment_labels = batch["sentiment_label"].to(self.device)
            complaint_labels = batch["complaint_label"].to(self.device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)

            # Forward pass (FP16 nếu có)
            if self.use_fp16:
                with autocast():
                    outputs = self.model(
                        input_ids, attention_mask, token_type_ids,
                        sentiment_labels, complaint_labels
                    )
                    loss = outputs["loss"] / self.grad_accum_steps
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(
                    input_ids, attention_mask, token_type_ids,
                    sentiment_labels, complaint_labels
                )
                loss = outputs["loss"] / self.grad_accum_steps
                loss.backward()

            total_loss += outputs["loss"].item()
            sent_loss_sum += outputs["sentiment_loss"].item()
            comp_loss_sum += outputs["complaint_loss"].item()
            n_batches += 1

            # Gradient accumulation: chỉ step optimizer sau grad_accum_steps
            if (step + 1) % self.grad_accum_steps == 0:
                if self.use_fp16:
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                grad_norm_sum += grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                n_opt_steps += 1

                self.scheduler.step()  # ⚡ Chỉ step scheduler khi optimizer step
                self.optimizer.zero_grad()

            # Update progress bar
            current_lr = self.scheduler.get_last_lr()[0]
            progress_bar.set_postfix({
                "loss": f"{total_loss/n_batches:.4f}",
                "s_loss": f"{sent_loss_sum/n_batches:.4f}",
                "c_loss": f"{comp_loss_sum/n_batches:.4f}",
                "lr": f"{current_lr:.2e}",
            })

        epoch_time = time.time() - epoch_start_time

        return {
            "loss": total_loss / max(n_batches, 1),
            "sentiment_loss": sent_loss_sum / max(n_batches, 1),
            "complaint_loss": comp_loss_sum / max(n_batches, 1),
            "learning_rate": current_lr,
            "gradient_norm": grad_norm_sum / max(n_opt_steps, 1),
            "epoch_time_sec": epoch_time,
        }


# %% [markdown]
## 📊 Evaluate 1 Epoch (Validation / Test)

### Quy trình:
# 1. **eval() mode**: Tắt dropout, không tính gradients.
# 2. **Forward pass**: Tính loss + collect predictions.
# 3. **Mask -1**: Chỉ tính metrics trên samples có nhãn cho từng task.
# 4. **Compute metrics**: Gọi `compute_metrics()` từ evaluator module.

### Metrics trả về:
# - `loss`: Average loss trên toàn bộ split.
# - `macro_f1_sentiment`: Macro-F1 cho sentiment (metric chính).
# - `accuracy_sentiment`: Accuracy cho sentiment.
# - `macro_f1_complaint`: Macro-F1 cho complaint.
# - `accuracy_complaint`: Accuracy cho complaint.
# - `sentiment_metrics` / `complaint_metrics`: Dict đầy đủ.

# %%
    def evaluate_epoch(self, split: str = "val") -> Dict:
        """Evaluate trên val hoặc test split."""
        self.model.eval()
        loader = self.loaders.get(split)
        if loader is None:
            logger.warning(f"Không có loader cho split '{split}'")
            return {}

        all_sentiment_preds, all_sentiment_labels = [], []
        all_complaint_preds, all_complaint_labels = [], []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"[{split.upper()}]", leave=False):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                sentiment_labels = batch["sentiment_label"].to(self.device)
                complaint_labels = batch["complaint_label"].to(self.device)
                token_type_ids = batch.get("token_type_ids")
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(self.device)

                outputs = self.model(
                    input_ids, attention_mask, token_type_ids,
                    sentiment_labels, complaint_labels
                )

                total_loss += outputs["loss"].item()
                n_batches += 1

                # Collect predictions
                preds = self.model.predict(input_ids, attention_mask, token_type_ids)

                # Sentiment (chỉ lấy samples có nhãn)
                sent_mask = (sentiment_labels != -1).cpu().numpy()
                if sent_mask.any():
                    all_sentiment_preds.extend(preds["sentiment_pred"][sent_mask])
                    all_sentiment_labels.extend(sentiment_labels.cpu().numpy()[sent_mask])

                # Complaint (chỉ lấy samples có nhãn)
                comp_mask = (complaint_labels != -1).cpu().numpy()
                if comp_mask.any():
                    all_complaint_preds.extend(preds["complaint_pred"][comp_mask])
                    all_complaint_labels.extend(complaint_labels.cpu().numpy()[comp_mask])

        # Compute metrics
        metrics = {"loss": total_loss / max(n_batches, 1)}

        if all_sentiment_labels:
            sent_metrics = compute_metrics(
                all_sentiment_labels, all_sentiment_preds, task="sentiment"
            )
            metrics["macro_f1_sentiment"] = sent_metrics["macro_f1"]
            metrics["accuracy_sentiment"] = sent_metrics["accuracy"]
            metrics["sentiment_metrics"] = sent_metrics

        if all_complaint_labels:
            comp_metrics = compute_metrics(
                all_complaint_labels, all_complaint_preds, task="complaint"
            )
            metrics["macro_f1_complaint"] = comp_metrics["macro_f1"]
            metrics["accuracy_complaint"] = comp_metrics["accuracy"]
            metrics["complaint_metrics"] = comp_metrics

        return metrics


# %% [markdown]
## 💾 Save & Load Checkpoint

### Cấu trúc checkpoint:
# ```python
# {
#     "epoch": int,                    # Epoch hiện tại
#     "model_state_dict": dict,        # Weights của model
#     "optimizer_state_dict": dict,    # Trạng thái optimizer
#     "scheduler_state_dict": dict,    # Trạng thái scheduler
#     "metrics": dict,                 # Metrics validation
#     "config": dict,                  # Config gốc (để tái tạo model)
# }
# ```

# **Best model**: Được lưu riêng thành `best_model.pt` khi metric validation tốt nhất.

# %%
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False) -> str:
        """Lưu checkpoint (bao gồm class weights để resume chính xác)."""
        # Lấy sentiment_class_weights từ loss function của model
        sentiment_weights = None
        if hasattr(self.model, 'sentiment_loss_fn') and hasattr(self.model.sentiment_loss_fn, 'weight'):
            w = self.model.sentiment_loss_fn.weight
            if w is not None:
                sentiment_weights = w.cpu().tolist()

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": {k: v for k, v in metrics.items() if not isinstance(v, dict)},
            "config": self.config,
            "sentiment_class_weights": sentiment_weights,  # Lưu để resume/predict đồng nhất
        }
        name = f"checkpoint_epoch{epoch+1}.pt"
        path = self.checkpoint_dir / name
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"✅ Best model saved: {best_path}")
            self.best_checkpoint_path = str(best_path)

        return str(path)

    def load_best_checkpoint(self) -> None:
        """Load best checkpoint."""
        if self.best_checkpoint_path and Path(self.best_checkpoint_path).exists():
            # 🔒 weights_only=True để bảo mật
            try:
                checkpoint = torch.load(self.best_checkpoint_path, map_location=self.device, weights_only=True)
            except TypeError:
                checkpoint = torch.load(self.best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded best checkpoint từ epoch {checkpoint['epoch']+1}")
        else:
            logger.warning("Không tìm thấy best checkpoint!")


# %% [markdown]
## 🚀 Main Training Loop

### Toàn bộ quy trình huấn luyện:
# 1. **Setup** model, tokenizer, dataloaders, optimizer, scheduler.
# 2. **Loop qua từng epoch**:
#    - Train 1 epoch → log metrics.
#    - Evaluate trên validation set → log F1.
#    - Lưu checkpoint mỗi epoch (best model riêng).
#    - Early stopping nếu F1 không cải thiện.
# 3. **Load best model** để test.
# 4. **Final test evaluation** → report metrics.
# 5. **Save tokenizer** cho inference sau này.

# %%
    def train(self, dfs: Dict[str, pd.DataFrame]) -> Dict:
        """
        Main training loop.

        Returns:
            Dict chứa training history và best metrics
        """
        if not hasattr(self, 'model'):
            self.setup(dfs)

        logger.info("\n" + "=" * 60)
        logger.info("BẮT ĐẦU TRAINING MULTI-TASK PHOBERT")
        logger.info(f"  Strategy: {self.strategy}")
        logger.info(f"  Epochs: {self.epochs}")
        logger.info(f"  λ (complaint): {self.lambda_complaint}")
        logger.info(f"  Early stopping patience: {self.early_stop_patience}")
        logger.info("=" * 60 + "\n")

        start_time = time.time()

        for epoch in range(self.start_epoch, self.epochs):
            logger.info(f"\nEpoch {epoch+1}/{self.epochs}")

            # Train
            train_metrics = self.train_epoch(epoch)
            self.history["train"].append(train_metrics)
            logger.info(
                f"Train - Loss: {train_metrics['loss']:.4f} | "
                f"Sent: {train_metrics['sentiment_loss']:.4f} | "
                f"Comp: {train_metrics['complaint_loss']:.4f} | "
                f"LR: {train_metrics['learning_rate']:.2e} | "
                f"GradNorm: {train_metrics['gradient_norm']:.4f} | "
                f"Time: {train_metrics['epoch_time_sec']:.1f}s"
            )

            # Validate
            if "val" in self.loaders:
                val_metrics = self.evaluate_epoch("val")
                self.history["val"].append(val_metrics)

                sent_f1 = val_metrics.get("macro_f1_sentiment", 0)
                comp_f1 = val_metrics.get("macro_f1_complaint", 0)
                val_loss = val_metrics.get("loss", 999)

                logger.info(
                    f"Val   - Loss: {val_loss:.4f} | "
                    f"Sentiment F1: {sent_f1:.4f} | "
                    f"Complaint F1: {comp_f1:.4f}"
                )

                # Early stopping theo metric chính
                monitor_metric = val_metrics.get(self.early_stop_metric, sent_f1)
                is_best = monitor_metric > self.best_val_metric

                if is_best:
                    self.best_val_metric = monitor_metric
                    self.save_checkpoint(epoch, val_metrics, is_best=True)
                else:
                    self.save_checkpoint(epoch, val_metrics, is_best=False)

                if self.early_stopping(monitor_metric):
                    logger.info(f"⏹ Early stopping tại epoch {epoch+1}")
                    break

        elapsed = time.time() - start_time
        logger.info(f"\nTraining hoàn thành! Thời gian: {elapsed/60:.1f} phút")

        # Load best model cho test
        self.load_best_checkpoint()

        # Final evaluation trên test
        test_metrics = {}
        if "test" in self.loaders:
            logger.info("\n[FINAL TEST EVALUATION]")
            test_metrics = self.evaluate_epoch("test")
            logger.info(f"Test Sentiment Macro-F1: {test_metrics.get('macro_f1_sentiment', 0):.4f}")
            logger.info(f"Test Complaint Macro-F1: {test_metrics.get('macro_f1_complaint', 0):.4f}")

        # Save tokenizer cho inference
        tokenizer_path = self.checkpoint_dir / "tokenizer"
        self.tokenizer.save_pretrained(str(tokenizer_path))

        return {
            "history": self.history,
            "best_val_metric": self.best_val_metric,
            "test_metrics": test_metrics,
            "best_checkpoint": self.best_checkpoint_path,
        }


# %% [markdown]
## ▶️ Main Entry Point
### Chạy training từ command line

# **Cách dùng:**
# ```bash
# python src/training/trainer.py --config configs/config.yaml
# python src/training/trainer.py --config configs/config.yaml --epochs 20 --lambda_complaint 0.3
# python src/training/trainer.py --config configs/config.yaml --resume checkpoints/checkpoint_epoch5.pt
# ```

# **Override parameters:**
# - `--model_name`: Override model (VD: `vinai/phobert-base-v2`).
# - `--epochs`: Số epoch.
# - `--lambda_complaint`: Trọng số complaint loss.
# - `--resume`: Tiếp tục từ checkpoint.

# %%
def parse_args():
    parser = argparse.ArgumentParser(description="Train Multi-task PhoBERT")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None,
                        help="Override model name trong config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lambda_complaint", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override random seed (mặc định: 42 từ config)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training")
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()

    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Override từ args
    if args.model_name:
        config["phobert"]["model_name"] = args.model_name
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.lambda_complaint is not None:
        config["training"]["lambda_complaint"] = args.lambda_complaint
    if args.seed is not None:
        config["training"]["seed"] = args.seed
        logger.info(f"Seed override: {args.seed}")

    # Load data
    data_dir = args.data_dir or config.get("paths", {}).get("processed_data_dir", "data/processed")
    dfs = {}
    for split in ["train", "val", "test"]:
        path = Path(data_dir) / f"{split}.csv"
        if path.exists():
            dfs[split] = pd.read_csv(path, encoding="utf-8")
            logger.info(f"Loaded {split}: {len(dfs[split])} samples")

    if not dfs:
        logger.error(f"Không tìm thấy dữ liệu trong {data_dir}. Chạy data_loader.py trước!")
        sys.exit(1)

    # Train
    trainer = MultiTaskTrainer(config)

    if args.resume:
        trainer.setup(dfs)
        trainer.load_checkpoint(args.resume)
    else:
        trainer.setup(dfs)

    results = trainer.train(dfs)

    # Save results
    results_path = Path(config.get("paths", {}).get("checkpoint_dir", "checkpoints")) / "training_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "best_val_metric": results["best_val_metric"],
            "best_checkpoint": results["best_checkpoint"],
            "test_sentiment_f1": results["test_metrics"].get("macro_f1_sentiment"),
            "test_complaint_f1": results["test_metrics"].get("macro_f1_complaint"),
        }, f, indent=2, default=str)
    logger.info(f"Training results saved: {results_path}")


if __name__ == "__main__":
    main()
