# ICIIT · EfficientHCCRNet

Thư mục này lưu các checkpoint FP32 của 34 run được báo cáo trong Bảng 2–4 của bản thảo ICIIT 2027. Các cấu hình trong Bảng 2 và 3 dùng seed 7, 17 và 29, train 100 epoch trên CASIA-HWDB1.0–1.1 với 3.755 lớp và chọn checkpoint bằng validation Top-1.

Bảng 4 dùng Dense EfficientHCCRNet + CosFace seed 7 trên HWDB1.0–1.2 (7.185 lớp). Thư mục run giữ checkpoint được chọn qua validation và file deployment FP32 đã dùng để đo 97,134% trên HWDB Test, 96,526% trên ICDAR-2013.

- Bảng 2 gồm EfficientHCCRNet và sáu backbone đối chứng dùng CosFace, cùng MSCS-ASA dùng linear softmax.
- Bảng 3 so sánh linear softmax, normalized softmax, ArcFace và CosFace trên EfficientHCCRNet. Ba checkpoint CosFace cũng được dùng trong Bảng 2.

| Thư mục | Nội dung |
| --- | --- |
| `checkpoints/` (ZIP) | Checkpoint được chọn, labels và metadata để tải model. |
| [benchmarks](benchmarks/summary.csv) | Validation, HWDB test và ICDAR-2013. Có [metrics theo checkpoint](benchmarks/checkpoint-metrics.tsv) và [bảng mean ± SD mẫu](benchmarks/experiment-metrics-mean-std.tsv). |
| [configs](configs/) | Recipe, dữ liệu audit và snapshot mã nguồn. |
| [metrics](metrics/runs.csv) | Danh mục run, manifest, SHA-256 và lịch sử training. |

Dùng môi trường phù hợp với [receipt runtime](configs/source/runtime.json).

```sh
python artifacts/ICIIT/configs/reproduce.py hwdb11/baseline/efficient-hccr-cosface/seed-07 --check
python artifacts/ICIIT/configs/reproduce.py hwdb11/reproduce/mscs-asa-softmax/seed-07 --check
```

Bỏ `--check` để train lại. Dùng `--manifest` và `--output` để chỉ định đường dẫn dữ liệu và thư mục kết quả.

## Release assets

Download `ICIIT-2027-artifacts.zip` and `SHA256SUMS.txt` from release `iciit-2027-v1.0`. Verify the ZIP hash, then extract it under `artifacts/` in this repository. The archive includes the 34 checkpoint runs and their accompanying metadata. The [CPU latency summary](benchmarks/cpu/windows-continuous-20261130T140011+0700/summary.csv) and [verification record](benchmarks/cpu/windows-continuous-20261130T140011+0700/verification.json) cover both vocabulary sizes.
