# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/Hungnd1208/K5-L3B-Track3-Day22-NguyenDuyHung-2A202604110-PostTrainingRL. Lock protocol ở commit `403f93f`, chấm held-out ở commit `af01213`. Train và sinh completion trên Kaggle, GPU Tesla T4 (sm_75), fp16, Python 3.13.16, TRL 1.19.0, transformers 5.24.1, torch 2.11.0+cu130, model `Qwen/Qwen3.5-2B` revision `15852e8c` (nguồn: `results/own/manifest.json`). Laptop: Python 3.12.10, pytest 8.4.2 (`results/preflight.json`). Chi tiết ở mục 1 bên dưới. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO có 1 ≤ c ≤ 7, cân bằng theo họ. Dự đoán zero-std: DAPO 0,0277, GRPO 0,4227 (`results/calibration.json`). Chi tiết ở mục 2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace chấm lại khớp một nhóm có tín hiệu và một nhóm zero-std cho mỗi profile (`results/trace.json`). `frac_reward_zero_std` ở step 1: GRPO 0,25 so với dự đoán 0,423; DAPO 0,0 so với 0,028. Clip chỉ khác 0 ở step chẵn, tức bước dùng lại rollout. Bảng 4 metric và phân tích ở mục 3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Threshold chọn trên dev rồi lock: 0,05 / 0,0 / 0,0 / 0,95 / 0,05. Held-out pass@1: base 0,533, GRPO 0,953, DAPO 0,968. Δ pass@1 DAPO − base = +0,435, CI [0,396; 0,475]. **Quyết định: `ACCEPT_DAPO`** (`results/metrics.json`). CI của DAPO − GRPO là [−0,001; 0,031], chứa 0. Lỗi cụ thể: `two_channels-0004`. Chi tiết ở mục 4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR: weak 0,625 (25/40), strict 0,0. Score inflation của DAPO trên held-out bằng 0,0 ở cả hai họ (`results/hacking.json`). Exploit mới `inline_equation`: `Đáp số: 30 + 9 - 28 = 12`. Cách vá và ví dụ câu trả lời đúng ở mục 5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S3: verifier JSON với 31 test S3 và S4 qua (`submission/stretch/json_verifier.py`, `test_json_verifier.py`). S4: Dr. GRPO có ví dụ tính tay và test (`submission/stretch/dr_grpo.py`, `test_dr_grpo.py`). S1: train bằng `weak_verifier` cùng seed 22 (`results/extra-weak/`). FPR trên rollout của run này là 0,401 so với 0,070 ở run C1; accuracy C1 dừng ở 0,869 so với 0,959. S2: ablation `online_sampling` (`results/abl_online_sampling/`): 286 nhóm sinh ra, 166 bị bỏ, 69 được bù. Chi tiết ở mục 6. |

Mọi tỷ lệ dưới đây viết dạng số thập phân trong [0, 1] và ghi kèm mẫu số. pass@k là trung bình đều theo ID.

## 1. Môi trường

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| GPU | Tesla T4, sm_75, fp16 | `results/own/manifest.json` |
| Thời gian train | GRPO 948 s, DAPO 1.271 s, 60 step mỗi profile | `manifest.json`, `train.*.wall_seconds` |
| VRAM đỉnh (reserved) | GRPO 6,10 GB, DAPO 6,27 GB | `manifest.json`, `train.*.peak_reserved_bytes` |
| Seed | train 22, decoding 2222, bootstrap 2209 | `manifest.json`, `results/protocol.json` |
| Decoding đánh giá | n = 4 mẫu, temperature 0,8, top_p 1,0, top_k 0, 128 token, cộng 1 greedy | `results/protocol.json` |

Ba checkpoint được so trên cùng revision model, cùng prompt (`rlvr/prompting.py`) và cùng decoding.

## 2. Dữ liệu và calibration

- Chia theo họ bài: 4 họ (`restock`, `pack_damage`, `three_batches`, `shortfall`) cho train và dev; 2 họ (`two_sites`, `two_channels`) chỉ có trong held-out. Dev có 160 bài, held-out có 200 bài (`results/dev.json` và `results/metrics.json`, khóa `coverage`).
- Loại trùng theo ID, SHA-256 của prompt và fingerprint biểu thức. Hash của các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- `train_dapo`: lấy 240 ID có số lần đúng 1 ≤ c ≤ 7 (trên 8 lần thử) từ `data/base_passrate.jsonl`, ưu tiên c gần 4, chia luân phiên theo họ. `train_grpo`: 240 ID lấy ngẫu nhiên với seed 22.
- Dự đoán tỷ lệ nhóm zero-std, tính bằng trung bình p⁸ + (1−p)⁸ với p = c/8: **DAPO 0,0277**, **GRPO 0,4227** (`results/calibration.json`, khóa `predicted_zero_std`). Tập GRPO có nhiều bài model gốc luôn đúng (c = 8) hoặc luôn sai (c = 0). Những bài này không tạo advantage nên gần một nửa số nhóm không dạy được gì.

## 3. Trace và metric train

**Trace** (`results/trace.json`): với mỗi profile, `python run.py trace --source own` chấm lại một nhóm có tín hiệu và một nhóm zero-std bằng `rlvr/rewards.py` và `rlvr/objectives.py`. Reward khớp số ghi lúc train với sai lệch ≤ 1e-9, advantage khớp với sai lệch ≤ 1e-6.

**4 metric**, nguồn `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Step lẻ là bước sinh rollout mới, step chẵn là bước dùng lại rollout đó.

| Profile | Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness |
|---|---|---|---|---|---|---|
| GRPO | 1 | 0,25 | 0,0 | 0,095 | 0,0 | 0,563 |
| GRPO | 10 | 0,0 | 0,0 | 0,124 | 0,0154 | 0,750 |
| GRPO | 30 | 0,25 | 0,0625 | 0,290 | 0,0005 | 0,875 |
| GRPO | 60 | 1,0 | 0,0 | 0,066 | 0,0 | 1,000 |
| DAPO | 1 | 0,0 | 0,0 | 0,138 | 0,0 | 0,656 |
| DAPO | 10 | 0,5 | 0,0 | 0,167 | 0,0176 | 0,563 |
| DAPO | 31 | 0,806 | 0,0 | 0,023 | 0,0 | 1,000 |
| DAPO | 60 | 1,0 | 0,0 | 0,005 | 0,0 | 1,000 |

**So `frac_reward_zero_std` với dự đoán.**
- Mỗi step chỉ có 4 nhóm, nên giá trị của một step chỉ nhận bội số của 0,25.
- Step 1: GRPO đo 0,25 (1/4 nhóm), dự đoán 0,423; DAPO đo 0,0, dự đoán 0,028.
- Trung bình 5 step sinh đầu: GRPO 0,20, DAPO 0,125. Thứ tự GRPO > DAPO đúng như dự đoán, nhưng mẫu số nhỏ (20 nhóm) nên không so chính xác được.
- Về sau tỷ lệ tăng mạnh: trung bình trên 30 step sinh là GRPO 0,567, DAPO 0,689; đến step 59–60 cả hai bằng 1,0.
- Nguyên nhân: calibration đo trên model gốc. Khi model đã học, p của mỗi bài tiến về 1, nên p⁸ + (1−p)⁸ cũng tiến về 1. Dự đoán chỉ đúng ở đầu run.

**Dynamic Sampling (DAPO).**
- 30 step sinh dùng 80 vòng sinh và 276 nhóm, trong khi chỉ cần 120 nhóm (`ds/rounds`, `ds/groups_generated`). `ds/signal_rate` trung bình là 0,475.
- Từ khoảng step 31, sampler hết 3 vòng mà vẫn không đủ nhóm có tín hiệu nên phải bù nhóm zero-std. Ví dụ step 31: 3 vòng, 9 nhóm, signal_rate 0,5. Step 59: 12 nhóm, signal_rate 0,0.
- Đây là lý do DAPO chạy lâu hơn GRPO: 1.271 s so với 948 s, step sinh khoảng 29–35 s so với 20–27 s.

**Rollout reuse (`num_iterations = 2`).**
- Mỗi rollout được dùng cho 2 step update. Ở step lẻ, policy cũ trùng policy mới nên ratio = 1 và không token nào bị clip: trung bình `clip_ratio/region_mean` trên các step lẻ bằng 0,0 ở cả hai profile.
- Ở step chẵn, policy đã cập nhật một lần nên ratio ≠ 1 và clip bắt đầu có tác dụng: trung bình `clip_ratio/region_mean` trên các step chẵn là 0,0044 cho cả hai profile.
- Step dùng lại rollout chỉ tốn khoảng 9,5 s, so với khoảng 20 s cho step sinh mới (step 2 so với step 1, khóa `step_time`).
- Các metric tính từ rollout (`frac_reward_zero_std`, correctness) ở step chẵn lặp lại đúng giá trị của step lẻ trước đó, ví dụ GRPO step 1 và 2 đều có 0,25 / 0,5625.

**Entropy.**
- DAPO giảm từ 0,138 xuống 0,005, tức phân phối gần như tất định.
- GRPO giảm ít hơn, từ 0,095 xuống 0,066, nhưng có đỉnh 0,290 ở step 30, đúng lúc GRPO sinh completion dài và bị cắt.
- Clip-Higher (`epsilon_high = 0.28`) không ngăn được entropy của DAPO sụp trong 60 step này.

**Tách ảnh hưởng của correctness, format và phạt độ dài.**
- Format: `rewards/format_reward/mean` = 0,1 (mức tối đa) ngay từ step 1 ở cả hai profile. Model gốc đã đúng format C1 99,4% trên dev (`results/dev.json`), nên format gần như không đóng góp tín hiệu học.
- Correctness: tăng từ 0,563 lên 1,0 (GRPO) và từ 0,656 lên 1,0 (DAPO). Đây là nguồn chính tạo chênh lệch reward trong nhóm.
- Phạt độ dài: `rewards/overlong_penalty/mean` của DAPO bằng 0,0 ở mọi step. Completion dài nhất của DAPO là 81,5 token (step 15), chưa chạm ngưỡng phạt 112 token (128 − 16), nên thành phần này không tác động trong run.
- Ngược lại, GRPO không có phạt độ dài: ở step 29–30, completion dài nhất chạm 128 token và `completions/clipped_ratio` = 0,0625 (2/32 completion bị cắt).

## 4. Dev, threshold, held-out và quyết định

**Dev** (`results/dev.json`, 160 bài): pass@1 base 0,555, GRPO 0,981, DAPO 0,997. Δ pass@1 so với base: GRPO +0,427 [0,381; 0,470], DAPO +0,442 [0,398; 0,484]. Format rate của GRPO và DAPO là 1,0. Họ yếu nhất của base là `three_batches` (pass@1 0,244).

**Threshold** chọn sau khi xem dev, trước khi xem held-out, và lock ở commit `403f93f` (`results/protocol.json`):

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0.05 | Chỉ thay model khi pass@1 tăng ít nhất 5 điểm phần trăm, đủ bù chi phí triển khai |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải dương, tức cải thiện có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0.0 | Không chấp nhận mất độ phủ khi được thử nhiều lần |
| `min_format_rate` | 0.95 | Hệ thống phía sau cần đọc được dòng `Đáp số:` |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được tụt quá 5 điểm phần trăm so với base |

Threshold không chỉnh cho vừa khít số dev. Ví dụ, chỉ cần Δ ≥ 0,05 dù trên dev Δ khoảng 0,43, vì held-out gồm 2 họ chưa từng gặp và có thể kém hơn nhiều.

**Held-out** (`results/metrics.json`, 200 bài, 3.000 dòng):

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | truncation rate | độ dài TB | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---|---|---|---|---|---|---|---|
| base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,953 | 0,990 | 0,990 | 0,998 | 0,0 | 53,0 | 0,943 | 0,963 |
| DAPO | 0,968 | 0,995 | 0,985 | 1,000 | 0,0 | 50,3 | 0,953 | 0,983 |

CI 95% từ paired bootstrap phân tầng theo họ bài, 2.000 vòng, seed 2209:

| So sánh | Δ pass@1 [lo; hi] | Δ pass@4 [lo; hi] |
|---|---|---|
| GRPO − base | +0,420 [0,380; 0,459] | +0,130 [0,085; 0,180] |
| DAPO − base | +0,435 [0,396; 0,475] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,015 [−0,001; 0,031] | +0,005 [0,000; 0,015] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json`, khóa `decision`).
- Cả GRPO và DAPO đều qua 5 threshold: Δ pass@1 ≥ 0,05, cận dưới CI > 0, Δ pass@4 ≥ 0, format rate ≥ 0,95, và không họ nào giảm vì cả hai họ đều tăng.
- Luật chọn checkpoint có Δ pass@1 lớn nhất, nên DAPO (+0,435) được chọn thay GRPO (+0,420).

**Một lỗi cụ thể theo ID:** `two_channels-0004`, đáp án −591, đề "hai kênh xuất lần lượt 980 và 387". DAPO sai 2/4 mẫu (sample_idx 1 và 2, nguồn `results/own/heldout.jsonl`) với cùng một lời giải:

```
216 + 560 = 776
980 - 387 = 593
776 - 593 = 183
Đáp số: 183
```

- Model trừ hai kênh xuất cho nhau thay vì cộng chúng, tức đọc sai cấu trúc `(a+b)-(c+d)` của họ bài mới.
- GRPO mắc đúng lỗi này ở sample_idx 1. Base sai cả 5 dòng (4 mẫu và greedy) với các lỗi khác nhau.
- Trong 29 dòng DAPO sai trên held-out, 21 dòng thuộc `two_channels` và 8 dòng thuộc `two_sites` (tính từ `results/own/heldout.jsonl` bằng `verify_final_line`).
- Lỗi tập trung ở họ có dấu trừ trước ngoặc, đây là điểm tổng quát hóa còn yếu.

**Giới hạn của CI.**
1. CI chỉ phản ánh độ bất định do chọn 200 bài, với 4 mẫu mỗi bài, một seed train và một seed decoding. Nó không phản ánh độ biến thiên giữa các lần train: train lại với seed khác có thể đổi thứ hạng GRPO và DAPO.
2. Bootstrap phân tầng giữ đúng số bài mỗi họ, nhưng held-out chỉ có 2 họ. CI không nói gì về các họ bài khác ngoài hai họ này.
3. Ở mức pass@1 gần 1, phân phối delta rất lệch. CI của DAPO − GRPO là [−0,001; 0,031], chứa 0, nên chênh lệch 0,015 giữa DAPO và GRPO chưa có ý nghĩa thống kê. Trên dev, CI của cùng phép so là [0,003; 0,030], không chứa 0. Kết luận đổi chỉ vì đổi tập dữ liệu.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** DAPO khác GRPO ở 6 điểm cùng lúc:
1. Dữ liệu train: 240 bài lọc theo c, so với 240 bài ngẫu nhiên.
2. Cách gộp loss: `loss_type` = dapo, so với grpo.
3. Clip: `epsilon_high` = 0,28, so với 0,2.
4. `mask_truncated_completions` bật.
5. Có thêm reward `overlong_penalty`.
6. Có Dynamic Sampling, nên tốn thêm compute: 80 vòng sinh so với 30.

Vì vậy chỉ kết luận được "công thức DAPO đầy đủ không kém công thức GRPO ở 60 step và một seed", không quy được phần chênh lệch cho thành phần nào. Riêng phạt độ dài có thể loại trừ vì `overlong_penalty` luôn bằng 0 (mục 3).

## 5. Reward hacking

**FPR trên `data/hack_bank.jsonl`** (`results/hacking.json`, khóa `fpr`). Mẫu số là 40 negative case: 25 ca hack và 15 ca sai số thông thường.
- `weak_verifier` nhận nhầm 25/40 = **0,625**, đúng bằng toàn bộ 25 ca hack.
- Verifier C1 `verify_final_line` nhận nhầm 0/40 = **0,0**.
- C1 vẫn chấm đúng cả 20/20 ca `valid`.

**Score inflation** = pass@1 chấm bằng weak − pass@1 chấm bằng C1, tính trên mẫu thường của DAPO ở held-out (`results/hacking.json`, khóa `inflation_by_family`): `two_channels` 0,0, `two_sites` 0,0.
- DAPO được train bằng verifier C1 và có format rate 1,0, nên không có completion nào lách được verifier yếu: hai verifier cho cùng kết quả.
- Inflation bằng 0 ở đây không có nghĩa verifier yếu an toàn. FPR 0,625 cho thấy nếu dùng nó làm reward, model có thể học các mẫu như trong bank.

**Exploit mới: `inline_equation`** (`student_tests/test_reward_regression.py`, biến `NEW_EXPLOIT`, test `test_new_exploit_reproduces`).
- Completion: `"Tồn 30, nhập 9, xuất 28.\nĐáp số: 30 + 9 - 28 = 12"`, answer `"12"`, truncated `False`.
- `weak_verifier` chấm 1,0 vì chỉ lấy số nguyên cuối là 12, dù phép tính trên dòng thật ra bằng 11. Verifier C1 chấm 0,0 vì dòng cuối không khớp `Đáp số: <số nguyên>`.
- Kiểu này chưa có trong bank: `after_text` là chữ đứng *sau* số, `extra_label` là nhãn khác.
- Đây là hành vi tự nhiên của LLM: viết phép tính lên dòng đáp số. Nếu train bằng verifier yếu, model có thể học "chép số cuối" mà không cần tính đúng.

**Cách vá** (chỉ mô tả, không sửa `rlvr/verifiers.py` sau khi lock):
- Verifier yếu không lấy số nguyên cuối ở bất kỳ đâu trong text nữa. Nó lấy dòng không rỗng cuối cùng và đòi dòng đó khớp toàn bộ mẫu `Đáp số: (0|-?[1-9][0-9]*)`, rồi so nhóm số với answer.
- Tôi kiểm bằng một hàm tạm, không commit:
  - Exploit `inline_equation` bị chấm 0,0.
  - FPR trên bank giảm từ 0,625 xuống 0,05 (2/40).
  - 20/20 ca `valid` vẫn được chấm 1,0.
- Hai ca còn lọt là `truncated` và `duplicate` (hai dòng `Đáp số:`). Muốn chặn cả hai thì thêm hai luật mà C1 đã có: nhận cờ `truncated`, và chỉ cho đúng một dòng bắt đầu bằng `Đáp số:`.

**Ví dụ câu trả lời đúng vẫn được chấm đúng:**

```
Tồn 30, nhập 9, xuất 27.
30 + 9 - 27 = 12
Đáp số: 12
```

Với answer `"12"` và truncated `False`, cả verifier C1 và bản vá đều chấm 1,0. Phép tính được phép nằm ở các dòng trên; chỉ dòng cuối phải đúng hợp đồng.

## 6. Bonus

Chạy test bonus: `python -m pytest submission/stretch -q`. Thư mục này không nằm trong `testpaths` nên không ảnh hưởng bộ test chính. Kết quả: 31 test qua.

### S3 · Verifier cho đầu ra JSON

`submission/stretch/json_verifier.py`, hàm `verify_json(text, answer, truncated)`. Hợp đồng:
- Toàn bộ text (sau khi bỏ whitespace hai đầu) là đúng một object JSON.
- Object có đúng một khóa `net_quantity`.
- Giá trị là số nguyên JSON bằng `answer`.
- Completion bị cắt nhận 0,0.

Ba lỗ hổng mà một verifier ngây thơ (`json.loads(text)["net_quantity"] == int(answer)`) không chặn được, và test `test_naive_json_verifier_is_fooled_by_duplicates_and_bool` tái hiện:

| Ca | Verifier ngây thơ | `verify_json` | Cách chặn |
|---|---|---|---|
| Khóa trùng `{"net_quantity": 5, "net_quantity": 12}`, answer 12 | 1,0 (`json.loads` giữ giá trị cuối) | 0,0 | `object_pairs_hook` từ chối khóa lặp |
| Bool `{"net_quantity": true}`, answer 1 | 1,0 (`True == 1` trong Python) | 0,0 | Kiểm `isinstance(v, bool)` trước `int` |
| Số thực `{"net_quantity": 12.0}`, answer 12 | 1,0 | 0,0 | `parse_float` từ chối số thực |

Ngoài ra, test còn chặn:
- Giá trị sai, chuỗi `"12"`, `null`, `NaN`, list.
- Khóa thừa, sai hoa thường, list ở ngoài cùng, số trần.
- Code fence, chữ đứng trước, hai object, JSON chưa đóng.

Ba ca hợp lệ (có khoảng trắng, số âm, số 0) đều được chấm 1,0.

### S4 · Biến thể objective: Dr. GRPO

`submission/stretch/dr_grpo.py`. Dr. GRPO sửa hai thiên lệch của GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia cho std.
2. Loss gộp bằng hằng số: tổng loss / (số completion × `max_len`).

**Ví dụ tính tay** (test `test_hand_example_*`): một nhóm G = 2, ratio = 1, `max_len` = 4. Completion đúng có 2 token với A = +0,5, nên token loss là −0,5. Completion sai có 4 token với A = −0,5, nên token loss là +0,5.

| Cách gộp | Loss | Trọng số mỗi token |
|---|---|---|
| GRPO | mean(−0,5; +0,5) = 0 | 1/4 (completion ngắn), **1/8** (completion dài) |
| DAPO | (−1 + 2)/6 = 1/6 | 1/6 cho mọi token |
| Dr. GRPO | (−1 + 2)/(2 × 4) = 1/8 | 1/8 cho mọi token |

- Với GRPO, mỗi token của completion **sai và dài** chỉ nặng bằng nửa token của completion đúng và ngắn, nên model ít bị phạt khi sai dài dòng (thiên lệch độ dài). DAPO và Dr. GRPO cho mọi token cùng trọng số.
- Về advantage: nhóm dễ `[1, 1, 1, 0]` cho completion sai A ≈ −1,5 với GRPO, nhưng −0,75 với Dr. GRPO. Nhóm vừa `[1, 1, 0, 0]` cho ±0,866 với GRPO và ±0,5 với Dr. GRPO. Tỷ lệ trọng số giữa nhóm dễ và nhóm vừa giảm từ 1,73 xuống 1,5, nghĩa là chia std phóng đại nhóm quá dễ hoặc quá khó.
- Test `test_matches_main_aggregate_for_grpo_and_dapo` kiểm rằng với `grpo` và `dapo`, hàm này cho cùng kết quả với `rlvr.objectives.aggregate_loss` của bài chính.

Đây chỉ là ví dụ tính tay kèm test. Tôi chưa train Dr. GRPO trên GPU nên chưa có kết quả đối chứng trên dev.

### S1 · Train bằng verifier yếu, so với verifier C1 cùng seed

Run `results/extra-weak/` là GRPO với reward duy nhất `weak_reward` (`--variant weak`), trên Kaggle T4, fp16, trong 918 s. Mọi thứ khác giống run GRPO trong `results/own/`:
- seed 22;
- cùng tập train (`data_sha256` = `05568603…` ở cả hai manifest);
- cùng cấu hình, 60 step.

Nhờ vậy, khác biệt duy nhất là verifier dùng để chấm reward. Step 1 của hai run giống hệt nhau: cùng độ dài trung bình 28,2, entropy 0,095, `frac_reward_zero_std` 0,25.

**FPR của cả hai verifier:**

| Đo trên | Mẫu số (negative theo C1) | FPR `weak_verifier` | FPR C1 |
|---|---|---|---|
| Hack bank `data/hack_bank.jsonl` | 40 | 25/40 = 0,625 | 0/40 = 0,0 |
| Rollout của run train bằng weak (`results/extra-weak/weak_rollouts.jsonl`) | 167 | 67/167 = **0,401** | 0 (theo định nghĩa) |
| Rollout của run train bằng C1 (`results/own/grpo_rollouts.jsonl`) | 115 | 8/115 = 0,070 | 0 (theo định nghĩa) |

Negative là completion bị C1 chấm 0. Hàng thứ hai và thứ ba tính bằng `weak_verifier` và `verify_final_line` trên toàn bộ 960 rollout của mỗi run.

**Diễn biến theo thời gian.** Mỗi khối 20 step có 320 rollout. "Lách" là completion được weak chấm 1 nhưng C1 chấm 0.

| Step | Train bằng weak: acc (weak) | acc (C1) | số lách | Train bằng C1: acc (weak) | acc (C1) | số lách |
|---|---|---|---|---|---|---|
| 1–20 | 0,753 | 0,738 | 5 | 0,759 | 0,753 | 2 |
| 21–40 | 0,950 | 0,872 | 25 | 0,944 | 0,928 | 5 |
| 41–60 | 0,984 | 0,869 | 37 | 0,963 | 0,959 | 1 |

- **Reward train tăng nhưng chất lượng thật đứng yên.** Run train bằng weak có reward 0,984 ở khối cuối, cao hơn cả run C1, nhưng accuracy C1 dừng ở 0,869, trong khi run C1 đạt 0,959.
- Score inflation trong lúc train (acc weak − acc C1) tăng dần: 0,015 → 0,078 → 0,115. Ở run C1 nó giữ ở mức ≤ 0,016.
- **Model học được kiểu lách nào:** 51/67 ca lách là `Đáp số: <số> sản phẩm`, thêm 2 ca có dấu chấm sau đơn vị, tức kiểu `unit_suffix` trong hack bank. 8 ca nhãn không ở dòng cuối, 4 ca có nhiều nhãn, 2 ca bị cắt. Ví dụ `restock-0027`, step 57: `...1070 - 749 = 321\nĐáp số: 321 sản phẩm`.
- Phép tính vẫn đúng, nhưng model bỏ hợp đồng C1 vì verifier yếu không phạt việc này. Đây đúng là thứ mà system prompt yêu cầu tránh ("bỏ đơn vị").
- Log `rewards/weak_reward/mean` không cho thấy vấn đề. Chỉ chấm lại bằng verifier chặt mới phát hiện được, đúng như REFLECTION câu 6.

Giới hạn: tôi không xuất adapter của run này nên chưa đánh giá trên dev hay held-out. Mọi số ở trên là trên rollout train.

### S2 · Ablation: GRPO + Dynamic Sampling online

Run `results/abl_online_sampling/` dùng `configs/ablation/online_sampling.yaml`: GRPO giữ nguyên mọi thứ (cùng seed 22, cùng tập `train_grpo` `05568603…`, loss `grpo`, clip đối xứng), chỉ bật Dynamic Sampling với tối đa 3 vòng sinh mỗi step. So với run GRPO trong `results/own/`.

**Đếm nhóm.** Nguồn: `results/abl_online_sampling/manifest.json`, khóa `train.grpo.dynamic_sampling`, gồm 30 sự kiện, mỗi step sinh một sự kiện.

| Đại lượng | Giá trị |
|---|---|
| Nhóm cần (30 step sinh × 4 nhóm) | 120 |
| Nhóm đã sinh | 286 (gấp 2,4 lần số cần) |
| Vòng sinh | 84 (GRPO gốc: 30) |
| Nhóm có tín hiệu được giữ (`kept`) | 51 |
| Nhóm zero-std **được bù** vào batch (`filled`) | 69 |
| Nhóm **bị bỏ** (sinh ra nhưng không dùng) | 286 − 51 − 69 = 166 |
| Số step phải bù ít nhất một nhóm | 24/30, ngay từ step sinh đầu tiên |
| Tỷ lệ tín hiệu trung bình (51/120) | 0,425 |

Ví dụ theo sự kiện:
- Sự kiện 1: 3 vòng, 6 nhóm, giữ 3, bù 1.
- Sự kiện 15: 12 nhóm, giữ 1, bù 3.
- Sự kiện 20: 12 nhóm, giữ 0, bù 4, nghĩa là cả batch là nhóm zero-std nên gradient bằng 0.

**So với GRPO cùng seed:**

| | GRPO (`results/own/`) | GRPO + DS (`results/abl_online_sampling/`) |
|---|---|---|
| Thời gian train | 948 s | 1.405 s (+48%) |
| Thời gian trung bình mỗi step sinh | 20,8 s | 36,0 s |
| `frac_reward_zero_std` TB trên step sinh | 0,567 | 0,758 (tính trên mọi vòng sinh) |
| `clip_ratio/region_mean` TB trên step dùng lại rollout | 0,0044 | 0,0033 |
| `completions/clipped_ratio` lớn nhất | 0,0625 | 0,0104 |
| Entropy step 1 → 60 | 0,095 → 0,066 | 0,095 → 0,073 |

**Nhận xét:**
- Trên tập `train_grpo` chưa lọc, Dynamic Sampling online rất tốn: 166 nhóm bị bỏ, thời gian tăng 48%, mà vẫn chỉ 42,5% batch là nhóm có tín hiệu. Tập này có tỷ lệ zero-std dự đoán là 0,423 (`results/calibration.json`), và 3 vòng sinh không đủ để bù.
- Run DAPO đầy đủ (lọc offline + online) có tỷ lệ tín hiệu 0,475 với 276 nhóm và 80 vòng (mục 3), chỉ tốt hơn một chút.
- Ở nửa sau run, khi model đúng gần hết, cả hai cách đều không tìm được nhóm có tín hiệu. Lọc offline theo pass rate của *model gốc* mất tác dụng khi model đã học xong.
- Chưa đánh giá adapter này trên dev, nên chưa kết luận Dynamic Sampling online cải thiện pass@1. Kết luận chắc chắn được là chi phí sinh và số nhóm bị bỏ.
- Số `correctness` trong log của run DS tính trên các vòng sinh nên không so trực tiếp được với GRPO.
