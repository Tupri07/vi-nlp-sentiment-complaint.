# Hệ Thống Phân Tích Cảm Xúc và Phát Hiện Khiếu Nại (Multi-task NLP)

Dự án này thực hiện việc phân loại đa nhiệm (Multi-task learning) cho tiếng Việt, bao gồm hai bài toán chính: **Phân tích cảm xúc** (Sentiment Analysis) và **Phát hiện khiếu nại** (Complaint Detection) dựa trên mô hình **PhoBERT**.

## 👤 Thông tin sinh viên
* **Họ và tên:** Nguyễn Hoàng Tú
* **Trường:** Đại học Mở TP.HCM (HCMOU)
* **Chuyên ngành:** Khoa học Dữ liệu và Toán học

---

## 📁 Cấu trúc thư mục
* `app/`: Giao diện ứng dụng demo (Streamlit).
* `checkpoints/`: Nơi lưu trữ trọng số mô hình đã huấn luyện.
* `configs/`: File cấu hình các tham số huấn luyện.
* `data/`: Dữ liệu thô và dữ liệu đã tiền xử lý.
* `reports/`: Chứa các biểu đồ đánh giá (Confusion Matrix, F1-score, Loss).
* `src/`: Mã nguồn xử lý dữ liệu, mô hình và pipeline.
* `TIEU_LUAN.pdf`: Báo cáo chi tiết nội dung nghiên cứu.
* `run_pipeline.py`: File chạy toàn bộ quy trình dự án.

---

## 🚀 Hướng dẫn cài đặt và vận hành

### 1. Cài đặt môi trường
Mở Terminal tại thư mục dự án và chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt

2. Tải mô hình đã huấn luyện (Model Weights)
Do giới hạn dung lượng của GitHub, file mô hình nặng 1.6 GB được lưu trữ trên Google Drive. Thầy và cá bạn vui lòng tải về và đặt vào thư mục checkpoints/ trước khi chạy thử nghiệm.

👉 Link Google Drive: Tải best_model.pt tại đây
https://drive.google.com/file/d/1QhH3kO_YObj9hceToKoymm5RX9fiC2J2/view?usp=sharing
3. Khởi chạy ứng dụng
Chạy quy trình phân tích tự động:

Bash

python run_pipeline.py
Chạy giao diện Demo trực quan (Streamlit):

Bash

streamlit run app/main.py

