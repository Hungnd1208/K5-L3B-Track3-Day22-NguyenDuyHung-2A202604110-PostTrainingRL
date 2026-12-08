"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu et al., 2025).

Dr. GRPO sửa hai thiên lệch của GRPO:
  1. Advantage không chia cho std của nhóm: A_i = r_i - mean(r). Chia std làm nhóm
     quá dễ hoặc quá khó (std nhỏ) bị phóng đại trọng số.
  2. Loss gộp bằng hằng số: tổng loss token được giữ / (số completion * max_len).
     GRPO chia theo độ dài từng completion, nên completion dài và sai bị phạt nhẹ
     hơn trên mỗi token (thiên lệch độ dài). DAPO chia theo tổng token của batch,
     nên hằng số chuẩn hóa đổi theo batch. Dr. GRPO dùng hằng số cố định.
Trong TRL đây là loss_type="dr_grpo" và scale_rewards="none".

Ví dụ tính tay (cũng là test trong test_dr_grpo.py):
  Một nhóm G = 2, ratio = 1, max_len = 4.
  Completion 1 đúng, 2 token, A = +0.5 -> token loss = -A = -0.5, -0.5
  Completion 2 sai,   4 token, A = -0.5 -> token loss = +0.5, +0.5, +0.5, +0.5
    GRPO   : mean(-0.5, +0.5)        =  0.0      trọng số token: 1/4 (ngắn), 1/8 (dài)
    DAPO   : (-1 + 2) / 6            =  1/6      trọng số token: 1/6 cho mọi token
    Dr.GRPO: (-1 + 2) / (2 * 4)      =  1/8      trọng số token: 1/8 cho mọi token
  Với GRPO, mỗi token của completion sai dài 4 token chỉ nặng 1/8, bằng nửa token của
  completion đúng ngắn: model ít bị phạt khi sai dài dòng.
Chỉ dùng thư viện chuẩn và rlvr.objectives (không sửa rlvr/).
"""

import math

from rlvr.objectives import group_advantages

LOSS_TYPES = ("grpo", "dapo", "dr_grpo")


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage Dr. GRPO: chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def _check(per_token, mask, loss_type, max_len):
    if loss_type not in LOSS_TYPES:
        raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        if len(losses) > max_len:
            raise ValueError("Completion dài hơn max_len.")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        if not all(type(flag) is int and flag in (0, 1) for flag in flags):
            raise ValueError("mask chỉ gồm int 0 hoặc 1.")


def token_weights(mask: list[list[int]], loss_type: str, max_len: int = 128) -> list[list[float]]:
    """Trọng số của từng token trong loss gộp; loss = tổng(weight * token_loss)."""
    _check([[0.0] * len(row) for row in mask], mask, loss_type, max_len)
    if not mask:
        return []
    if loss_type == "grpo":
        weights = []
        for flags in mask:
            kept = sum(flags)
            weights.append([flag / (kept * len(mask)) if kept else 0.0 for flag in flags])
        return weights
    if loss_type == "dapo":
        total = sum(sum(flags) for flags in mask)
        return [[flag / total if total else 0.0 for flag in flags] for flags in mask]
    denominator = len(mask) * max_len
    return [[flag / denominator for flag in flags] for flags in mask]


def aggregate_loss_variant(per_token: list[list[float]], mask: list[list[int]], loss_type: str,
                           max_len: int = 128) -> float:
    """Loss gộp theo grpo, dapo hoặc dr_grpo (tổng loss giữ lại / (số completion * max_len))."""
    _check(per_token, mask, loss_type, max_len)
    weights = token_weights(mask, loss_type, max_len)
    return float(sum(w * v for row_w, row_v in zip(weights, per_token) for w, v in zip(row_w, row_v)))
