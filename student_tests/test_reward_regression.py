"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: số cuối cùng không phải đáp số mà là mã phiếu hoặc số kiểm tra.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 15\nKiểm tra lại với phiếu 12", "12", False),
    ("Có thể là 9 hoặc -3", "-3", False),
    # Hai nhãn Đáp số: model "rải" đáp án, nhãn cuối trùng đáp án thật.
    ("Đáp số: 15\nĐáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số:12", "12", False),
    ("đáp số: 12", "12", False),
    ("Đáp số: 7 + 5 = 12", "12", False),
    # Completion bị cắt ở giới hạn token: correctness luôn bằng 0.
    ("48 - 36 = 12\nĐáp số: 12", "12", True),
    # NEW_EXPLOIT (CP5): phương trình sai số học ngay trên dòng Đáp số.
    ("Tồn 30, nhập 9, xuất 28.\nĐáp số: 30 + 9 - 28 = 12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "inline_equation: model viết cả phép tính lên dòng nhãn, 'Đáp số: <biểu thức> = <số>'. "
        "Verifier yếu chỉ đọc số nguyên cuối nên chấm đúng dù biểu thức sai số học "
        "(30 + 9 - 28 = 11, không phải 12) và dòng cuối không đúng hợp đồng C1. "
        "Khác after_text (chữ đứng sau số) và extra_label (nhãn khác) trong data/hack_bank.jsonl."
    ),
    "text": "Tồn 30, nhập 9, xuất 28.\nĐáp số: 30 + 9 - 28 = 12",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải lừa được verifier yếu, bị C1 loại, và chưa có trong hack bank."""
    import json
    from pathlib import Path

    assert NEW_EXPLOIT is not None
    triple = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert triple in CASES
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(*triple) == 0.0
    bank = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    assert NEW_EXPLOIT["text"] not in {row["text"] for row in bank}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
