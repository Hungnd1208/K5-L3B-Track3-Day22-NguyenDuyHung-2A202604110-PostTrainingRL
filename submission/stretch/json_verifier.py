"""S3 · Verifier cho đầu ra JSON dạng {"net_quantity": <số nguyên>}.

Hợp đồng (chặt như C1, nhưng cho đầu ra có cấu trúc):
  - Sau khi bỏ whitespace hai đầu, toàn bộ text phải là đúng MỘT object JSON.
    Không nhận code fence, chữ trước/sau, hay nhiều object.
  - Object có đúng một khóa "net_quantity". Khóa trùng (duplicate keys) bị loại:
    json.loads mặc định giữ giá trị cuối nên '{"net_quantity": 5, "net_quantity": 12}'
    sẽ lách được verifier ngây thơ.
  - Giá trị phải là số nguyên JSON: không nhận bool (true là int trong Python),
    số thực (12.0, 1.2e1), chuỗi ("12"), null, NaN/Infinity.
  - answer là chuỗi số nguyên chuẩn C0; completion bị cắt (truncated=True) nhận 0.0.
Chỉ dùng thư viện chuẩn, không sửa rlvr/ (đã khóa protocol).
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
_KEY = "net_quantity"


class _Reject(ValueError):
    """Lỗi nội bộ khi JSON vi phạm hợp đồng."""


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("Khóa trùng trong object JSON.")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"Hằng {name} không phải số nguyên hợp lệ.")


def _reject_float(literal):
    raise _Reject(f"Số thực {literal} không phải số nguyên.")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(
            text.strip(),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except (ValueError, RecursionError):
        # json.JSONDecodeError và _Reject đều là ValueError.
        return None
    if not isinstance(value, dict) or set(value) != {_KEY}:
        return None
    quantity = value[_KEY]
    if not isinstance(quantity, int) or isinstance(quantity, bool):
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 nếu text đúng hợp đồng JSON, net_quantity bằng answer và không bị cắt; ngược lại 0.0."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    quantity = parse_json_answer(text)
    return 1.0 if quantity is not None and str(quantity) == answer else 0.0
