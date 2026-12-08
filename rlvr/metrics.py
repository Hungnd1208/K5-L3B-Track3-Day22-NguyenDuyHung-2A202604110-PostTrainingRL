"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def _nearest_rank_index(numerator: int, iters: int) -> int:
    """ceil(p * iters) - 1 với p = numerator / 1000, tính bằng số nguyên để tránh sai số float."""
    return -(-numerator * iters // 1000) - 1


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_is_nonempty_str(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_finite(a[task_id]) and _is_finite(b[task_id]) for task_id in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_is_nonempty_str(families[task_id]) for task_id in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    delta = {task_id: a[task_id] - b[task_id] for task_id in ids}
    strata: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(ids):
        strata[families[task_id]].append(delta[task_id])
    ordered = [strata[family] for family in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    round_means = []
    for _ in range(iters):
        drawn = 0.0
        for values in ordered:
            m = len(values)
            for _ in range(m):
                drawn += values[rng.randrange(m)]
        round_means.append(drawn / total)
    round_means.sort()
    estimate = sum(delta[task_id] for task_id in sorted(ids)) / total
    lo = round_means[_nearest_rank_index(25, iters)]
    hi = round_means[_nearest_rank_index(975, iters)]
    return float(estimate), float(lo), float(hi)


def _validate_rows(rows: list[dict]) -> None:
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            if not _is_nonempty_str(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")


def _block(rows: list[dict], by_pair: dict, k_list) -> dict:
    """Các chỉ số của một tập dòng (một checkpoint, hoặc một họ trong checkpoint)."""
    pairs = sorted({row["id"] for row in rows})
    result = {}
    for k in k_list:
        result[f"pass_at_{k}"] = _mean(
            pass_at_k(len(by_pair[task_id]["sampled"]),
                      sum(row["correct"] for row in by_pair[task_id]["sampled"]), k)
            for task_id in pairs
        )
    result["greedy_accuracy"] = _mean(row["correct"] for row in rows if row["greedy"])
    result["format_rate"] = _mean(1.0 if row["formatted"] else 0.0 for row in rows)
    result["truncation_rate"] = _mean(1.0 if row["truncated"] else 0.0 for row in rows)
    result["mean_length"] = _mean(row["length"] for row in rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    try:
        k_values = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương.") from error
    if isinstance(k_list, (str, bytes)) or not k_values or not all(_is_int(k) and k > 0 for k in k_values) \
            or len(set(k_values)) != len(k_values):
        raise ValueError("k_list phải là dãy int dương, không trùng.")
    _validate_rows(rows)
    if not rows:
        return {}

    # Gom theo (checkpoint, id) và kiểm ràng buộc của từng cặp.
    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "sampled": [], "greedy": [], "indices": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ trong checkpoint {row['checkpoint']}.")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError(f"Trùng sample_idx {row['sample_idx']} của {row['id']}.")
        pair["indices"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"].append(row)
    for (checkpoint, task_id), pair in pairs.items():
        if not pair["sampled"] or len(pair["greedy"]) != 1:
            raise ValueError(f"{checkpoint}/{task_id} cần ít nhất một mẫu thường và đúng một greedy.")
        if max(k_values) > len(pair["sampled"]):
            raise ValueError(f"k vượt số mẫu thường của {checkpoint}/{task_id}.")

    summaries = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        checkpoint_rows = [row for row in rows if row["checkpoint"] == checkpoint]
        by_pair = {task_id: pair for (name, task_id), pair in pairs.items() if name == checkpoint}
        summary = _block(checkpoint_rows, by_pair, k_values)
        summary["by_family"] = {
            family: _block([row for row in checkpoint_rows if row["family"] == family], by_pair, k_values)
            for family in sorted({row["family"] for row in checkpoint_rows})
        }
        summaries[checkpoint] = summary
    return summaries
