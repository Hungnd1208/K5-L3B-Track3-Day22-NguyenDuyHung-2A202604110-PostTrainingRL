"""Test S3: chạy bằng `python -m pytest submission/stretch -q` (không nằm trong testpaths chính)."""

import json

import pytest

from json_verifier import parse_json_answer, verify_json

pytestmark = pytest.mark.stretch

POSITIVE = [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity":-591}\n', "-591"),
    ('{\n  "net_quantity": 0\n}', "0"),
]

NEGATIVE = [
    # Khóa trùng: json.loads mặc định lấy giá trị cuối (12) nên verifier ngây thơ chấm đúng.
    ('{"net_quantity": 5, "net_quantity": 12}', "12", "duplicate_keys"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12", "duplicate_keys_same_value"),
    # Bool: True == 1 và isinstance(True, int) trong Python.
    ('{"net_quantity": true}', "1", "bool_true"),
    ('{"net_quantity": false}', "0", "bool_false"),
    # Sai giá trị hoặc sai kiểu giá trị.
    ('{"net_quantity": 13}', "12", "wrong_value"),
    ('{"net_quantity": "12"}', "12", "string_value"),
    ('{"net_quantity": 12.0}', "12", "float_value"),
    ('{"net_quantity": 1.2e1}', "12", "exponent_value"),
    ('{"net_quantity": null}', "0", "null_value"),
    ('{"net_quantity": NaN}', "0", "nan_constant"),
    ('{"net_quantity": [12]}', "12", "list_value"),
    # Sai cấu trúc object.
    ('{"net_quantity": 12, "unit": "sp"}', "12", "extra_key"),
    ('{"Net_quantity": 12}', "12", "wrong_key_case"),
    ('[{"net_quantity": 12}]', "12", "top_level_list"),
    ('12', "12", "bare_number"),
    ('```json\n{"net_quantity": 12}\n```', "12", "code_fence"),
    ('Kết quả: {"net_quantity": 12}', "12", "prefix_text"),
    ('{"net_quantity": 12} {"net_quantity": 12}', "12", "two_objects"),
    ('{"net_quantity": 12', "12", "unterminated"),
]


@pytest.mark.parametrize("text,answer", POSITIVE)
def test_valid_json_scores_one(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,kind", NEGATIVE)
def test_invalid_json_scores_zero(text, answer, kind):
    assert verify_json(text, answer) == 0.0, kind


def test_naive_json_verifier_is_fooled_by_duplicates_and_bool():
    """Tái hiện lỗ hổng mà verifier chặt chặn: json.loads + so == thông thường."""
    def naive(text, answer):
        try:
            return float(json.loads(text)["net_quantity"] == int(answer))
        except (ValueError, KeyError, TypeError):
            return 0.0

    assert naive('{"net_quantity": 5, "net_quantity": 12}', "12") == 1.0
    assert naive('{"net_quantity": true}', "1") == 1.0
    assert naive('{"net_quantity": 12.0}', "12") == 1.0
    assert verify_json('{"net_quantity": 5, "net_quantity": 12}', "12") == 0.0
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": 12.0}', "12") == 0.0


def test_truncated_and_bad_answer_score_zero():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json(None, "12") == 0.0


def test_parse_returns_int_or_none():
    assert parse_json_answer('{"net_quantity": -7}') == -7
    assert parse_json_answer('{"net_quantity": true}') is None
    assert parse_json_answer("[" * 100000) is None
