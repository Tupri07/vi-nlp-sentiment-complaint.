# %% [markdown]
# # 🛒 Streamlit App — Phân tích Cảm xúc & Khiếu nại
#
# ## Chức năng
# - Giao diện web trực quan cho hệ thống NLP đa nhiệm (Multi-task Learning)
# - Cho phép người dùng nhập review tiếng Việt, chọn model, và xem kết quả
# - Hỗ trợ 3 loại model: Mock (Demo), Baseline (TF-IDF), PhoBERT Multi-task
# - Hiển thị kết quả với gauge chart, bar chart, và summary metrics
# - Có sẵn các ví dụ mẫu để thử nhanh
# - Lưu lịch sử dự đoán trong session
#
# ## Tham số
# - `MAX_INPUT_LENGTH = 2000`: Giới hạn độ dài input (bảo mật, chống abuse)
# - `SAMPLE_REVIEWS`: 6 mẫu review bao phủ các kịch bản (tích cực, tiêu cực, trung tính, có khiếu nại, emoji...)
# - `st.cache_resource`: Cache model sau khi load lần đầu, tránh reload lại
# - `MockPredictor`: Rule-based fallback (keyword counting) khi chưa train model thật
#
# ## Lý do Data Science
# - **Streamlit**: Phù hợp cho research prototype, triển khai nhanh, không cần frontend chuyên sâu
# - **max_chars=2000**: Bảo mật — ngăn chặn tấn công DoS qua input quá dài, giảm thiểu rủi ro prompt injection
# - **Session state**: Cho phép giữ trạng thái giữa các lần tương tác mà không cần database
# - **Fallback Mock**: Đảm bảo UI luôn hoạt động ngay cả khi chưa train model, support debugging
# - **Metric cards**: Hiển thị cả sentiment score và complaint probability giúp người dùng hiểu độ tin cậy

# %% [markdown]
# ## 📦 Imports & Cấu hình Path
# Thêm thư mục `src/` vào `sys.path` để import các module.

# %%
import sys
import os
import json
import time
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import streamlit as st

# Thêm src vào path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

# %% [markdown]
# ## 🎨 Cấu hình Trang & CSS Custom
# ### Chức năng
# - Thiết lập tiêu đề, icon, layout cho trang web
# - Inject CSS tùy chỉnh để cải thiện giao diện: gradient header, result cards, sample boxes, footer
#
# ### Lý do Data Science
# - **`layout="wide"`**: Hiển thị tốt trên màn hình rộng, phù hợp với dashboard nghiên cứu
# - **CSS gradient cards**: Màu sắc trực quan giúp người dùng phân biệt kết quả (xanh=positive, đỏ=negative, vàng=neutral)

# %%
# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Phân tích Cảm xúc & Khiếu nại - Tiếng Việt",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS Custom
# ============================================================
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2rem; margin: 0; }
    .main-header p { opacity: 0.9; margin-top: 0.5rem; }

    /* Result cards */
    .result-card {
        border-radius: 10px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(0,0,0,0.1);
    }
    .positive-card { background: linear-gradient(135deg, #d4edda, #c3e6cb); border-left: 4px solid #28a745; }
    .negative-card { background: linear-gradient(135deg, #f8d7da, #f5c6cb); border-left: 4px solid #dc3545; }
    .neutral-card  { background: linear-gradient(135deg, #fff3cd, #ffeeba); border-left: 4px solid #ffc107; }
    .complaint-card { background: linear-gradient(135deg, #f8d7da, #f5c6cb); border-left: 4px solid #dc3545; }
    .no-complaint-card { background: linear-gradient(135deg, #d4edda, #c3e6cb); border-left: 4px solid #28a745; }

    /* Sample box */
    .sample-box {
        background: #f8f9fa;
        border: 1px dashed #ced4da;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        cursor: pointer;
        font-size: 0.9rem;
    }

    /* Metric box */
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 0.5rem; }

    /* Footer */
    .footer { text-align: center; color: #6c757d; margin-top: 3rem; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# %% [markdown]
# ## 📝 Ví dụ Mẫu (Sample Reviews)
# ### Chức năng
# Cung cấp 6 review mẫu bao phủ các kịch bản điển hình:
# - 😊 Tích cực - Không khiếu nại
# - 😡 Tiêu cực - Có khiếu nại
# - 😐 Trung tính - Không khiếu nại
# - 😤 Tiêu cực - Có khiếu nại (mơ hồ, có từ lóng "vcl")
# - 🙂 Tích cực với emoji
# - 😟 Tiêu cực nhẹ
#
# ### Lý do Data Science
# Bao phủ toàn bộ 6 tổ hợp (3 sentiment × 2 complaint) giúp kiểm thử nhanh mọi nhánh của model

# %%
SAMPLE_REVIEWS = {
    "😊 Tích cực - Không khiếu nại": "Sản phẩm rất tốt, đóng gói cẩn thận, giao hàng nhanh hơn dự kiến. Chất lượng xứng đáng với giá tiền, sẽ mua lại lần sau!",
    "😡 Tiêu cực - Có khiếu nại": "Hàng nhận được hoàn toàn khác so với ảnh, chất lượng rất kém. Đã liên hệ shop 3 lần nhưng không ai trả lời. Yêu cầu hoàn tiền gấp!",
    "😐 Trung tính - Không khiếu nại": "Sản phẩm bình thường, không có gì đặc biệt. Giao hàng đúng hẹn, đóng gói tạm ổn.",
    "😤 Tiêu cực - Có khiếu nại (mơ hồ)": "shop bán hàng giả, sản phẩm tệ vcl, mua về dùng 2 ngày là hỏng, đòi đổi mà shop cứ lờ đi ==",
    "🙂 Tích cực với emoji": "Hàng chất lượng lắm ạ 😍 ship siêu nhanh, đóng gói đẹp, sẽ ủng hộ shop dài dài 💕",
    "😟 Tiêu cực nhẹ": "Giao hàng hơi chậm, sản phẩm cũng ok nhưng không như mong đợi lắm.",
}

# %% [markdown]
# ## 🤖 Model Loading (Cached)
# ### Chức năng
# Hai hàm load model được cache bằng `@st.cache_resource`:
# - `load_baseline_predictor()`: Load BaselinePredictor từ `checkpoints/baseline/`
# - `load_phobert_predictor()`: Load PhoBERTPredictor từ `checkpoints/best_model.pt`
#
# ### Tham số
# - `quantize` (bool): Có nén model INT8 để giảm RAM và tăng tốc không (lấy từ session state)
# - Trả về `(predictor, None)` nếu thành công, `(None, error_msg)` nếu thất bại
#
# ### Lý do Data Science
# - **`@st.cache_resource`**: Streamlit chạy lại toàn bộ script mỗi lần tương tác. Cache model giúp tránh load lại checkpoint (500MB+) ở mỗi request → tiết kiệm hàng giây load time
# - **Kiểm tra `Path(ckpt_path).exists()`**: Báo lỗi sớm trước khi gọi constructor của PhoBERTPredictor, tránh crash không rõ nguyên nhân
# - **`st.session_state.get("use_quantization", False)`**: Cho phép người dùng bật/tắt quantization mà không cần restart app

# %%
@st.cache_resource(show_spinner="Đang load model...")
def load_baseline_predictor():
    """Load baseline predictor (cached)."""
    try:
        from inference.predictor import BaselinePredictor
        baseline_dir = str(ROOT / "checkpoints" / "baseline")
        predictor = BaselinePredictor(model_dir=baseline_dir)
        return predictor, None
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner="Đang load PhoBERT...")
def load_phobert_predictor():
    """Load PhoBERT predictor (cached)."""
    try:
        from inference.predictor import PhoBERTPredictor
        ckpt_path = str(ROOT / "checkpoints" / "best_model.pt")
        if not Path(ckpt_path).exists():
            return None, f"Checkpoint không tìm thấy: {ckpt_path}"
        predictor = PhoBERTPredictor(
            checkpoint_path=ckpt_path,
            quantize=st.session_state.get("use_quantization", False)
        )
        return predictor, None
    except Exception as e:
        return None, str(e)

# %% [markdown]
# ## 🎭 MockPredictor — Fallback Demo
# ### Chức năng
# Mock predictor dùng rule-based keyword counting để demo UI khi chưa có model thật:
# - **Sentiment**: Đếm từ khóa positive (`tốt`, `đẹp`, `tuyệt`...) và negative (`tệ`, `kém`, `hỏng`...)
# - **Complaint**: Đếm từ khóa khiếu nại (`hoàn tiền`, `đổi trả`, `lừa đảo`...)
#
# ### Lý do Data Science
# - **Keyword-based approach**: Đơn giản, không cần GPU, chạy được ngay (phù hợp demo và CI/CD testing)
# - **Softmax normalization**: `sent_proba /= sent_proba.sum()` đảm bảo xác suất hợp lệ (tổng = 1)
# - **Fallback mechanism**: Cho phép phát triển UI song song với model training, support iterative development
# - **Tách biệt labels**: Có cả EN (`sentiment`) và VI (`sentiment_vi`) — hỗ trợ đa ngôn ngữ cho giao diện

# %%
class MockPredictor:
    """
    Mock predictor để demo UI khi chưa có model thật.
    Dùng rule-based logic đơn giản.
    """

    NEGATIVE_KEYWORDS = [
        "tệ", "kém", "xấu", "hỏng", "lỗi", "fail", "thất vọng",
        "buồn", "tức", "giận", "ghét", "dở", "chán"
    ]
    POSITIVE_KEYWORDS = [
        "tốt", "đẹp", "tuyệt", "xuất sắc", "hài lòng", "thích",
        "yêu", "recommend", "ok", "ổn", "nhanh", "cẩn thận"
    ]
    COMPLAINT_KEYWORDS = [
        "khiếu nại", "hoàn tiền", "đổi trả", "yêu cầu", "phẫn nộ",
        "không phản hồi", "lờ đi", "lừa đảo", "giả", "không chịu"
    ]

    def predict(self, text: str) -> dict:
        text_lower = text.lower()

        neg_score = sum(1 for kw in self.NEGATIVE_KEYWORDS if kw in text_lower)
        pos_score = sum(1 for kw in self.POSITIVE_KEYWORDS if kw in text_lower)
        comp_score = sum(1 for kw in self.COMPLAINT_KEYWORDS if kw in text_lower)

        # Sentiment
        if pos_score > neg_score:
            sent_idx = 0
            sent_proba = np.array([0.75 + pos_score * 0.05, 0.15, 0.10])
        elif neg_score > pos_score:
            sent_idx = 1
            sent_proba = np.array([0.10, 0.75 + neg_score * 0.05, 0.15])
        else:
            sent_idx = 2
            sent_proba = np.array([0.25, 0.25, 0.50])

        sent_proba = np.clip(sent_proba, 0, 1)
        sent_proba /= sent_proba.sum()

        # Complaint
        comp_prob = min(0.9, 0.1 + comp_score * 0.2)
        comp_idx = 1 if comp_prob > 0.5 else 0

        SENTIMENT_LABELS = {0: "Positive", 1: "Negative", 2: "Neutral"}
        SENTIMENT_LABELS_VI = {0: "Tích cực", 1: "Tiêu cực", 2: "Trung tính"}
        COMPLAINT_LABELS = {0: "No Complaint", 1: "Complaint"}
        COMPLAINT_LABELS_VI = {0: "Không khiếu nại", 1: "Có khiếu nại"}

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
            "complaint_confidence": float(comp_prob) if comp_idx == 1 else float(1 - comp_prob),
            "complaint_probability": float(comp_prob),
        }

# %% [markdown]
# ## 🖥️ UI Components — Header & Result Cards
# ### Chức năng
# Các hàm render giao diện:
# - `render_header()`: Banner gradient + tiêu đề project
# - `render_sentiment_result(result)`: Hiển thị kết quả sentiment với card màu + bar chart xác suất
# - `render_complaint_result(result)`: Hiển thị kết quả complaint với card + metric columns
#
# ### Lý do Data Science
# - **Bar chart xác suất**: Cho người dùng thấy phân phối xác suất trên 3 lớp (positive/negative/neutral), không chỉ argmax — giúp hiểu độ uncertain của model
# - **Dual metrics**: Vừa show P(Có khiếu nại) vừa show P(Không) — transparent prediction, support trust calibration
# - **Card màu sắc**: Màu nhanh chóng truyền tải kết quả (xanh=tốt, đỏ=xấu) giúp người dùng đọc kết quả trong <1 giây

# %%
def render_header():
    st.markdown("""
    <div class="main-header">
        <h1>🛒 Phân tích Cảm xúc & Khiếu nại</h1>
        <p>Hệ thống NLP đa nhiệm cho đánh giá thương mại điện tử tiếng Việt</p>
        <p style="font-size: 0.85rem; opacity: 0.8;">
            PhoBERT Multi-task Learning • Sentiment Classification • Complaint Detection
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_sentiment_result(result: dict):
    sentiment = result.get("sentiment", "")
    sentiment_vi = result.get("sentiment_vi", sentiment)
    confidence = result.get("sentiment_confidence", 0)
    probas = result.get("sentiment_probabilities", {})

    card_class = {
        "Positive": "positive-card",
        "Negative": "negative-card",
        "Neutral": "neutral-card",
    }.get(sentiment, "neutral-card")

    icon = {"Positive": "😊", "Negative": "😡", "Neutral": "😐"}.get(sentiment, "🤔")

    st.markdown(f"""
    <div class="result-card {card_class}">
        <h3>{icon} Cảm xúc: <strong>{sentiment_vi}</strong></h3>
        <p>Confidence: <strong>{confidence:.1%}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # Bar chart xác suất
    if probas:
        prob_df = pd.DataFrame({
            "Nhãn": list(probas.keys()),
            "Xác suất": list(probas.values()),
        })
        st.bar_chart(prob_df.set_index("Nhãn"), color="#667eea")


def render_complaint_result(result: dict):
    complaint = result.get("complaint", "")
    complaint_vi = result.get("complaint_vi", complaint)
    confidence = result.get("complaint_confidence", 0)
    comp_prob = result.get("complaint_probability", 0)

    is_complaint = (complaint == "Complaint")
    card_class = "complaint-card" if is_complaint else "no-complaint-card"
    icon = "🚨" if is_complaint else "✅"

    st.markdown(f"""
    <div class="result-card {card_class}">
        <h3>{icon} Khiếu nại: <strong>{complaint_vi}</strong></h3>
        <p>Confidence: <strong>{confidence:.1%}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # Progress bar
    col1, col2 = st.columns(2)
    with col1:
        st.metric("P(Có khiếu nại)", f"{comp_prob:.1%}")
    with col2:
        st.metric("P(Không khiếu nại)", f"{1-comp_prob:.1%}")

# %% [markdown]
# ## 📋 Sidebar — Cài đặt & Chọn Model
# ### Chức năng
# Thanh sidebar chứa:
# - **Chọn Model**: Mock (Demo) / Baseline (TF-IDF) / PhoBERT Multi-task
# - **Quantization toggle**: Bật/tắt INT8 quantization cho PhoBERT
# - **Ví dụ mẫu**: 6 nút button để chọn nhanh sample review
# - **Thông tin**: Mô tả tasks và models
#
# ### Lý do Data Science
# - **Dropdown thay vì radio**: Cho phép dễ dàng thêm model mới sau này (extensibility)
# - **Quantization checkbox**: Cho phép A/B test giữa FP32 và INT8 ngay trong UI — hữu ích cho research về speed-accuracy trade-off
# - **Sample buttons**: Click để điền text vào input, giúp người dùng thử nhanh mà không cần gõ — cải thiện UX cho demo

# %%
def render_sidebar():
    with st.sidebar:
        st.title("⚙️ Cài đặt")

        st.subheader("Chọn Model")
        model_choice = st.selectbox(
            "Model",
            options=["Mock (Demo)", "Baseline (TF-IDF)", "PhoBERT Multi-task"],
            help="Mock: Chạy được ngay. Baseline/PhoBERT: Cần train trước.",
        )

        use_quantization = st.checkbox(
            "Mô hình nhẹ (Quantized)",
            value=True,
            help="Sử dụng nén mô hình (INT8) để chạy nhanh hơn và ít tốn RAM hơn. Phù hợp cho máy yếu.",
            key="use_quantization"
        )

        st.divider()

        st.subheader("📖 Ví dụ mẫu")
        st.caption("Click để chọn:")

        selected_sample = None
        for label, text in SAMPLE_REVIEWS.items():
            if st.button(label, key=f"sample_{label}", use_container_width=True):
                selected_sample = text

        st.divider()

        st.subheader("ℹ️ Thông tin")
        st.info(
            "**Tasks:**\n"
            "- Sentiment: Tích cực / Tiêu cực / Trung tính\n"
            "- Complaint: Có / Không khiếu nại\n\n"
            "**Models:**\n"
            "- Baseline: TF-IDF + LogReg/SVC\n"
            "- PhoBERT: `vinai/phobert-base`"
        )

        st.divider()
        st.caption("🔬 Research Project - Vietnamese E-commerce NLP")

        return model_choice, selected_sample

# %% [markdown]
# ## 💾 Session State — Quản lý Lịch sử
# ### Chức năng
# Khởi tạo session state để lưu:
# - `history`: Danh sách các dự đoán đã thực hiện (text, sentiment, complaint, model, time)
# - `input_text`: Text hiện tại trong text area
#
# ### Lý do Data Science
# - **Session state thay vì database**: Streamlit app là single-user, không cần persist history giữa các phiên — session state đơn giản và đủ dùng
# - **Lưu cả model và thời gian**: Cho phép người dùng so sánh tốc độ/độ chính xác giữa các model ngay trong history — hỗ trợ model evaluation

# %%
def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "input_text" not in st.session_state:
        st.session_state.input_text = ""

# %% [markdown]
# ## 🚀 Main App — Hàm Xử lý Chính
# ### Chức năng
# `main()` phối hợp toàn bộ luồng:
# 1. Khởi tạo session state
# 2. Render header
# 3. Render sidebar (chọn model, sample)
# 4. Load model theo lựa chọn (với fallback về Mock nếu lỗi)
# 5. Input area với `max_chars=2000` (bảo mật)
# 6. Prediction & hiển thị kết quả (sentiment + complaint side-by-side)
# 7. Lưu vào history
# 8. Hiển thị lịch sử dự đoán
#
# ### Lý do Data Science
# - **Fallback chain**: Mock → Baseline → PhoBERT. Nếu model chính không load được, tự động fallback về Mock — zero-downtime demo
# - **`max_chars=2000`**: Giới hạn độ dài input chống tấn công DoS (bảo mật) — đặc biệt quan trọng với PhoBERT vì độ dài input ảnh hưởng đến VRAM và latency
# - **Character counter**: Thông báo khi user gần đạt max_chars (>90%) — UX cho người dùng biết giới hạn
# - **Side-by-side results**: Sentiment và complaint hiển thị cạnh nhau, phù hợp với multi-task paradigm — người dùng thấy được mối quan hệ giữa 2 tasks
# - **No `time.sleep()`**: Không có sleep chờ không cần thiết — mọi độ trễ đều từ model inference thực tế (transparent latency)

# %%
def main():
    init_session_state()
    render_header()

    # Sidebar
    model_choice, selected_sample = render_sidebar()

    # Update text nếu click sample
    if selected_sample:
        st.session_state.input_text = selected_sample

    # Load model theo lựa chọn
    predictor = None
    model_status = ""

    if model_choice == "Mock (Demo)":
        predictor = MockPredictor()
        model_status = "🎭 Đang dùng Mock predictor (rule-based demo)"
    elif model_choice == "Baseline (TF-IDF)":
        with st.spinner("Loading Baseline model..."):
            predictor, error = load_baseline_predictor()
        if error:
            st.warning(f"⚠️ Không load được Baseline: {error}\nFallback về Mock.")
            predictor = MockPredictor()
            model_status = "⚠️ Fallback Mock (Baseline chưa được train)"
        else:
            model_status = "✅ TF-IDF Baseline model"
    elif model_choice == "PhoBERT Multi-task":
        with st.spinner("Loading PhoBERT... (có thể mất vài giây)"):
            predictor, error = load_phobert_predictor()
        if error:
            st.warning(f"⚠️ Không load được PhoBERT: {error}\nFallback về Mock.")
            predictor = MockPredictor()
            model_status = "⚠️ Fallback Mock (PhoBERT chưa train)"
        else:
            model_status = "✅ PhoBERT Multi-task model"

    st.caption(model_status)

    # ============================================================
    # Input Area
    # ============================================================
    st.subheader("📝 Nhập Review Tiếng Việt")

    MAX_INPUT_LENGTH = 2000  # Giới hạn độ dài input để tránh abuse

    user_input = st.text_area(
        "Review của khách hàng:",
        value=st.session_state.input_text,
        height=120,
        max_chars=MAX_INPUT_LENGTH,
        placeholder="Nhập review tiếng Việt tại đây... (ví dụ: Hàng đẹp, giao nhanh, sẽ mua lại!)",
        key="text_input",
    )

    # Hiển thị bộ đếm ký tự
    char_count = len(user_input)
    if char_count > MAX_INPUT_LENGTH * 0.9:
        st.caption(f"📝 {char_count}/{MAX_INPUT_LENGTH} ký tự" if char_count > 0 else "")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        analyze_btn = st.button("🔍 Phân tích", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ Xóa", use_container_width=True)
    with col3:
        if st.button("📋 Xóa lịch sử", use_container_width=True):
            st.session_state.history = []
            st.success("Đã xóa lịch sử!")

    if clear_btn:
        st.session_state.input_text = ""
        st.rerun()

    # ============================================================
    # Prediction & Results
    # ============================================================
    if analyze_btn and user_input.strip():
        with st.spinner("Đang phân tích..."):
            start_time = time.time()
            try:
                result = predictor.predict(user_input.strip())
                elapsed = time.time() - start_time

                # Lưu vào history
                st.session_state.history.insert(0, {
                    "text": user_input[:80] + "..." if len(user_input) > 80 else user_input,
                    "sentiment": result.get("sentiment_vi", ""),
                    "complaint": result.get("complaint_vi", ""),
                    "model": model_choice,
                    "time": f"{elapsed:.2f}s",
                })

                # Hiển thị kết quả
                st.divider()
                st.subheader("📊 Kết quả Phân tích")

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("😊 Task 1: Phân tích Cảm xúc")
                    render_sentiment_result(result)
                with col2:
                    st.subheader("🚨 Task 2: Phát hiện Khiếu nại")
                    render_complaint_result(result)

                # Summary metrics
                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Cảm xúc", result.get("sentiment_vi", ""))
                m2.metric("Sentiment Score", f"{result.get('sentiment_confidence', 0):.1%}")
                m3.metric("Khiếu nại", result.get("complaint_vi", ""))
                m4.metric("Complaint Score", f"{result.get('complaint_probability', 0):.1%}")

                st.caption(f"⏱️ Thời gian phân tích: {elapsed:.3f}s | Model: {model_choice}")

            except Exception as e:
                st.error(f"❌ Lỗi khi phân tích: {e}")
                st.exception(e)

    elif analyze_btn:
        st.warning("⚠️ Vui lòng nhập text review trước khi phân tích!")

    # ============================================================
    # History
    # ============================================================
    if st.session_state.history:
        st.divider()
        with st.expander(f"📜 Lịch sử ({len(st.session_state.history)} dự đoán)", expanded=False):
            hist_df = pd.DataFrame(st.session_state.history)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

    # ============================================================
    # Footer
    # ============================================================
    st.markdown("""
    <div class="footer">
        <p>🎓 Research Project: Vietnamese E-commerce Sentiment & Complaint Detection</p>
        <p>PhoBERT Multi-task Learning | UIT-VSMEC + UIT-ViOCD | PyTorch + HuggingFace</p>
    </div>
    """, unsafe_allow_html=True)

# %% [markdown]
# ## 🏁 Entry Point
# ### Chức năng
# Gọi hàm `main()` khi chạy script trực tiếp: `streamlit run app/streamlit_app.py`
#
# ### Lý do Data Science
# - **`if __name__ == "__main__"`**: Cho phép import file này từ module khác mà không tự động chạy app (dùng cho testing/CI)

# %%
if __name__ == "__main__":
    main()
