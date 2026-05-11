"""
src/preprocessing/text_cleaner.py
-----------------------------------------
Module tiền xử lý văn bản tiếng Việt cho bài toán sentiment & complaint.

Bao gồm:
  - Chuẩn hóa Unicode (NFC)
  - Xử lý teencode/viết tắt phổ biến
  - Xử lý emoji → text mô tả hoặc xóa
  - Loại bỏ ký tự lặp (vddddd → vd)
  - Chuẩn hóa dấu câu
  - Tách từ bằng underthesea

Giả định:
  - underthesea đã cài đặt và có dữ liệu từ điển
  - Nếu underthesea không available, fallback về simple word split
"""

import re
import unicodedata
import logging
from typing import Optional, List

# Thử import underthesea (tách từ chính xác nhất cho tiếng Việt)
try:
    from underthesea import word_tokenize
    UNDERTHESEA_AVAILABLE = True
except ImportError:
    UNDERTHESEA_AVAILABLE = False
    logging.warning("underthesea không khả dụng.")

# Fallback: pyvi (nhẹ hơn, vẫn tách từ được tiếng Việt)
try:
    from pyvi import ViTokenizer
    PYVI_AVAILABLE = True
except ImportError:
    PYVI_AVAILABLE = False
    logging.warning("pyvi không khả dụng. Sử dụng split cơ bản (kém chính xác cho tiếng Việt).")

# Thử import emoji
try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False

logger = logging.getLogger(__name__)


# ============================================================
# TEENCODE DICTIONARY - Từ điển viết tắt / teencode tiếng Việt
# (Tổng hợp từ các nguồn học thuật + thực tế thương mại điện tử)
# ============================================================
TEENCODE_DICT = {
    # Từ phủ định / khẳng định
    "ko": "không",
    "k": "không",
    "kg": "không",
    "kh": "không",
    "khong": "không",
    "kông": "không",
    "hok": "không",
    "hk": "không",

    # Đại từ
    "mk": "mình",
    "mik": "mình",
    "mjk": "mình",
    "t": "tôi",
    "mj": "mình",
    "m": "mình",

    # Từ cảm thán
    "ok": "ổn",
    "oke": "ổn",
    "okey": "ổn",
    "okz": "ổn",
    "vs": "với",
    "dc": "được",
    "đc": "được",
    "đk": "được",
    "dk": "được",
    "đợc": "được",
    "đuọc": "được",
    "đuoc": "được",

    # Tính từ / trạng từ
    "ns": "nhanh",
    "qá": "quá",
    "wa": "quá",
    "lm": "làm",
    "r": "rồi",
    "ms": "mới",
    "nx": "nữa",
    "na": "nào",

    # Cụm từ phổ biến
    "ship": "giao hàng",
    "shipper": "nhân viên giao hàng",
    "shop": "cửa hàng",
    "sp": "sản phẩm",
    "hàng": "sản phẩm",
    "ib": "inbox",
    "lv": "làm việc",
    "bh": "bao giờ",
    "bt": "bình thường",
    "cb": "chuẩn bị",
    "th": "thứ",
    "tn": "tin nhắn",
    "tl": "trả lời",
    "sd": "sử dụng",
    "cl": "chất lượng",
    "gd": "giao diện",

    # Từ đánh giá
    "xịn": "tốt",
    "chất": "chất lượng",
    "xịt": "kém",
    "dở": "kém",
    "fail": "thất bại",
    "sad": "buồn",
    "wow": "tuyệt vời",
    "nice": "đẹp",
    "good": "tốt",
    "bad": "xấu",
    "fake": "giả",
    "real": "thật",

    # Từ e-commerce
    "freeship": "miễn phí giao hàng",
    "voucher": "phiếu giảm giá",
    "hoàn tiền": "hoàn tiền",
    "hủy đơn": "hủy đơn hàng",
    "đổi trả": "đổi trả hàng",
}

# Build a compiled regex for teencode replacement: word-boundary aware, sorted by key length DESC
# so longer keys (e.g., "freeship") match before shorter ones (e.g., "ship")
_TEENCODE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(TEENCODE_DICT.keys(), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# Pre-compiled regex patterns for normalizer (used as defaults)
_EMOJI_REMOVE_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
_REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
_PUNCT_REPEAT_PATTERN = re.compile(r"([!?.,;:])\1+")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")
_SPECIAL_CHAR_PATTERN = re.compile(
    r"[^\w\s.,!?;:()\-\"'àáâãèéêìíòóôõùúýăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỷỹ]",
    flags=re.UNICODE | re.IGNORECASE,
)


# ============================================================
# TextCleaner Class
# ============================================================
class TextCleaner:
    """
    Lớp tiền xử lý văn bản tiếng Việt.

    Workflow:
        clean(text) → normalize_unicode → handle_emoji
                    → normalize_punctuation → remove_repeated_chars
                    → apply_teencode → tokenize → clean text
    """

    def __init__(
        self,
        use_word_segment: bool = True,
        handle_emoji: str = "remove",   # "remove", "replace", hoặc "keep"
        remove_repeated: bool = True,
        handle_teencode: bool = True,
        lowercase: bool = True,
        min_length: int = 3,
    ):
        """
        Args:
            use_word_segment: Dùng underthesea để tách từ (nếu có)
            handle_emoji: Cách xử lý emoji - "remove" / "replace" / "keep"
            remove_repeated: Loại bỏ ký tự lặp (aaaa → a)
            handle_teencode: Áp dụng từ điển teencode
            lowercase: Chuyển về chữ thường
            min_length: Độ dài tối thiểu sau khi xử lý
        """
        self.use_word_segment = use_word_segment and (UNDERTHESEA_AVAILABLE or PYVI_AVAILABLE)
        self.handle_emoji = handle_emoji
        self.remove_repeated = remove_repeated
        self.handle_teencode = handle_teencode
        self.lowercase = lowercase
        self.min_length = min_length

        # Assign pre-compiled patterns to instance for caching
        self._repeated_char_pattern = _REPEATED_CHAR_PATTERN
        self._punct_repeat_pattern = _PUNCT_REPEAT_PATTERN
        self._multi_space_pattern = _MULTI_SPACE_PATTERN
        self._special_char_pattern = _SPECIAL_CHAR_PATTERN
        self._teencode_pattern = _TEENCODE_PATTERN
        self._emoji_remove_pattern = _EMOJI_REMOVE_PATTERN

        if use_word_segment and not (UNDERTHESEA_AVAILABLE or PYVI_AVAILABLE):
            logger.warning("word_segment=True nhưng không có underthesea/pyvi. Fallback to split().")

    def normalize_unicode(self, text: str) -> str:
        """Chuẩn hóa Unicode về dạng NFC (cần thiết với tiếng Việt)."""
        return unicodedata.normalize("NFC", text)

    def handle_emoji_text(self, text: str) -> str:
        """Xử lý emoji theo mode đã chọn."""
        if self.handle_emoji == "keep":
            return text
        if self.handle_emoji == "remove":
            if EMOJI_AVAILABLE:
                return emoji.replace_emoji(text, replace="")
            else:
                # Fallback: xóa bằng regex unicode range (pre-compiled)
                return self._emoji_remove_pattern.sub("", text)
        if self.handle_emoji == "replace":
            if EMOJI_AVAILABLE:
                # Chuyển emoji thành text mô tả tiếng Anh
                return emoji.demojize(text, delimiters=(" ", " "))
            return text
        return text

    def remove_repeated_chars(self, text: str) -> str:
        """
        Loại bỏ ký tự lặp quá nhiều lần.
        Ví dụ: 'haaaaaang' → 'hang', 'đẹpppp' → 'đẹp'
        Giữ tối đa 2 ký tự giống nhau liên tiếp (để handle 'ưm', 'mm'...)
        """
        return self._repeated_char_pattern.sub(r"\1\1", text)

    def normalize_punctuation(self, text: str) -> str:
        """
        Chuẩn hóa dấu câu:
        - Loại bỏ dấu câu lặp: !!!! → !
        - Chuẩn hóa khoảng trắng
        - Giữ dấu . , ! ? ; :
        """
        text = self._punct_repeat_pattern.sub(r"\1", text)
        text = self._multi_space_pattern.sub(" ", text)
        text = self._special_char_pattern.sub(" ", text)
        text = self._multi_space_pattern.sub(" ", text)
        return text.strip()

    def apply_teencode(self, text: str) -> str:
        """
        Thay thế teencode bằng từ chuẩn (word-level).
        Sử dụng regex callback thay vì split/join để nhanh hơn.
        """
        def _replace(match):
            key = match.group(1).lower()
            return TEENCODE_DICT.get(key, match.group(1))

        return self._teencode_pattern.sub(_replace, text)

    def word_segment(self, text: str) -> str:
        """
        Tách từ tiếng Việt.
        Ưu tiên: underthesea (RDRSegmenter, chính xác nhất) → pyvi (nhẹ) → fallback.
        Ví dụ: 'hàng giao nhanh' → 'hàng_giao nhanh'
        """
        if not self.use_word_segment:
            return text

        # Ưu tiên underthesea (chính xác nhất, dùng RDRSegmenter bên trong)
        if UNDERTHESEA_AVAILABLE:
            try:
                return word_tokenize(text, format="text")
            except Exception as e:
                logger.debug(f"underthesea word_tokenize lỗi: {e}. Thử pyvi...")

        # Fallback: pyvi (ViTokenizer, nhẹ hơn)
        if PYVI_AVAILABLE:
            try:
                return ViTokenizer.tokenize(text)
            except Exception as e:
                logger.debug(f"pyvi tokenize lỗi: {e}. Fallback.")

        return text

    def clean(self, text: str) -> Optional[str]:
        """
        Pipeline tiền xử lý hoàn chỉnh.

        Returns:
            Chuỗi đã làm sạch, hoặc None nếu quá ngắn sau xử lý.
        """
        if not isinstance(text, str) or not text.strip():
            return None

        # 1. Chuẩn hóa Unicode
        text = self.normalize_unicode(text)

        # 2. Lowercase (trước teencode lookup)
        if self.lowercase:
            text = text.lower()

        # 3. Xử lý emoji
        text = self.handle_emoji_text(text)

        # 4. Loại bỏ ký tự lặp
        if self.remove_repeated:
            text = self.remove_repeated_chars(text)

        # 5. Áp dụng teencode dictionary
        if self.handle_teencode:
            text = self.apply_teencode(text)

        # 6. Chuẩn hóa dấu câu
        text = self.normalize_punctuation(text)

        # 7. Tách từ
        text = self.word_segment(text)

        # 8. Kiểm tra độ dài tối thiểu
        if len(text.split()) < self.min_length:
            logger.debug(f"Text quá ngắn sau xử lý: '{text}'")
            return None

        return text.strip()

    def batch_clean(self, texts: List[str], show_progress: bool = False) -> List[Optional[str]]:
        """
        Làm sạch một danh sách text (vectorized list comprehension).

        Returns:
            Danh sách kết quả đã làm sạch - None nếu quá ngắn
        """
        if show_progress:
            logger.info(f"Đang xử lý {len(texts)} texts...")
            results = []
            for i, text in enumerate(texts):
                if i > 0 and i % 1000 == 0:
                    logger.info(f"  ... {i}/{len(texts)}")
                results.append(self.clean(text))
            logger.info(f"Hoàn thành xử lý {len(texts)} texts.")
            return results

        # Fast path: list comprehension (no progress logging overhead)
        return [self.clean(text) for text in texts]


# ============================================================
# DEMO / Quick Test
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    sample_reviews = [
        "Hàng nhận được đúng mô tả, ship nhanh lắm, sẽ mua lại!!!",
        "sp tệ quá ko như hình, bị hư luôn r, đổi trả mà shop k chịu ==",
        "mua đc 3 ngày đã hỏng, yêu cầu hoàn tiền mà shop cứ lờ đi 😡😡😡",
        "bth ko có gì đặc biệt, tạm ổn thôi",
        "haaaaaaaaang giao nhanh thiệt, đóng gói đẹp, xuất sắc!!!",
        "giao hàng chậm vcl, đặt 2 tuần chưa nhận được, liên hệ shop không trả lời",
        "ok oke",   # Quá ngắn - sẽ bị lọc
    ]

    cleaner = TextCleaner(
        use_word_segment=False,   # Tắt để test nhanh không cần underthesea
        handle_emoji="remove",
        remove_repeated=True,
        handle_teencode=True,
        lowercase=True,
    )

    print("=" * 60)
    print("DEMO TEXT CLEANER - Tiền xử lý tiếng Việt")
    print("=" * 60)
    for review in sample_reviews:
        cleaned = cleaner.clean(review)
        print(f"\n[INPUT]  : {review}")
        print(f"[OUTPUT] : {cleaned}")
    print("=" * 60)
