"""Test S4: ví dụ tính tay của Dr. GRPO (xem docstring dr_grpo.py)."""

import pytest

from dr_grpo import aggregate_loss_variant, dr_grpo_advantages, token_weights
from rlvr.objectives import aggregate_loss, group_advantages

pytestmark = pytest.mark.stretch

# Nhóm G = 2: completion đúng 2 token (A = +0.5), completion sai 4 token (A = -0.5), ratio = 1.
PER_TOKEN = [[-0.5, -0.5], [0.5, 0.5, 0.5, 0.5]]
MASK = [[1, 1], [1, 1, 1, 1]]


def test_hand_example_three_aggregations():
    assert aggregate_loss_variant(PER_TOKEN, MASK, "grpo", 4) == pytest.approx(0.0)
    assert aggregate_loss_variant(PER_TOKEN, MASK, "dapo", 4) == pytest.approx(1 / 6)
    assert aggregate_loss_variant(PER_TOKEN, MASK, "dr_grpo", 4) == pytest.approx(1 / 8)


def test_hand_example_token_weights_show_length_bias():
    grpo = token_weights(MASK, "grpo", 4)
    assert grpo == [[1 / 4, 1 / 4], [1 / 8] * 4], "GRPO: token của completion dài nhẹ hơn."
    assert token_weights(MASK, "dapo", 4) == [[1 / 6] * 2, [1 / 6] * 4]
    assert token_weights(MASK, "dr_grpo", 4) == [[1 / 8] * 2, [1 / 8] * 4]


def test_matches_main_aggregate_for_grpo_and_dapo():
    cases = [
        ([[-1.0], [1.0, 1.0, 1.0, 5.0]], [[1], [1, 1, 1, 0]]),
        ([[3.0], []], [[1], []]),
        ([[0.2, -0.4, 0.7]], [[1, 0, 1]]),
    ]
    for per_token, mask in cases:
        for loss_type in ("grpo", "dapo"):
            assert aggregate_loss_variant(per_token, mask, loss_type, 8) == pytest.approx(
                aggregate_loss(per_token, mask, loss_type))


def test_dr_grpo_constant_normalizer_and_mask():
    # Token bị mask không góp loss nhưng mẫu số vẫn là số completion * max_len.
    assert aggregate_loss_variant([[2.0, 9.0], [4.0]], [[1, 0], [1]], "dr_grpo", 3) == pytest.approx(6 / 6)
    assert aggregate_loss_variant([], [], "dr_grpo", 4) == 0.0


def test_dr_grpo_advantages_skip_std():
    # Nhóm dễ [1,1,1,0]: GRPO chia std mẫu 0.5 nên completion sai có A ≈ -1.5; Dr. GRPO giữ -0.75.
    assert dr_grpo_advantages([1, 1, 1, 0], 4) == pytest.approx([0.25, 0.25, 0.25, -0.75])
    grpo, _ = group_advantages([1, 1, 1, 0], 4)
    assert grpo[3] == pytest.approx(-0.75 / (0.5 + 1e-4))
    # Nhóm vừa [1,1,0,0]: GRPO ±0.866, Dr. GRPO ±0.5. Tỷ lệ nhóm dễ/nhóm vừa đổi từ 1.73 về 1.5.
    assert dr_grpo_advantages([1, 1, 0, 0], 4) == pytest.approx([0.5, 0.5, -0.5, -0.5])


def test_rejects_bad_input():
    for args in ((PER_TOKEN, MASK, "x", 4), (PER_TOKEN, MASK, "dr_grpo", 3), (PER_TOKEN, MASK, "dr_grpo", 0),
                 ([[1.0]], [[2]], "dr_grpo", 4)):
        with pytest.raises(ValueError):
            aggregate_loss_variant(*args)
