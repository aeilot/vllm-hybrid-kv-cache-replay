| model config | vLLM | retention | window | KV budget/rank | vLLM TTFT mean | simulator | error mean / p90 / p99 | median per-request \|Δ TTFT\| | requests with equal prefix hit | steps with identical schedule and free blocks |
|---|---|---|---|---|---|---|---|---|---|---|
| dsv4-like-traceB | e5515106 | dense | rfc71516-window | 0.2 GiB | 2.316 s | 2.316 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3370/3370 |
| dsv4-like-traceB | e5515106 | dense | rfc71516-window | 1 GiB | 0.496 s | 0.496 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3061/3061 |
| dsv4-like-traceB | e5515106 | sparse | rfc71516-window | 0.15 GiB | 3.526 s | 3.526 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3604/3604 |
| dsv4-like-traceB | e5515106 | sparse | rfc71516-window | 0.2 GiB | 2.316 s | 2.316 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3370/3370 |
| dsv4-like-traceB | e5515106 | sparse | rfc71516-window | 0.25 GiB | 1.612 s | 1.612 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3233/3233 |
| dsv4-like-traceB | e5515106 | sparse | rfc71516-window | 0.5 GiB | 0.546 s | 0.546 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3061/3061 |
| dsv4-like-traceB | e5515106 | sparse | rfc71516-window | 1 GiB | 0.496 s | 0.496 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3061/3061 |
| dsv4-like-traceB | e5515106 | sparse | traceB-w2-5039.783 | 0.2 GiB | 2.598 s | 2.598 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2418/2418 |
| dsv4-like-traceB | e5515106 | sparse | traceB-w3-3642.057 | 0.2 GiB | 0.829 s | 0.829 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1224/1224 |
| dsv4-like-traceB | e5515106 | sparse | traceB-w4-6532.548 | 0.2 GiB | 3.726 s | 3.726 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1683/1683 |
| dsv4-like-traceB | e5515106 | sparse | traceB-w5-5106.553 | 0.2 GiB | 2.528 s | 2.528 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 2705/2705 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 0.5 GiB | 1.743 s | 1.743 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1536/1536 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 0.5 GiB | 0.046 s | 0.046 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3598/3598 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 1 GiB | 0.122 s | 0.122 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 1 GiB | 0.044 s | 0.044 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3611/3611 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1 GiB | 2.527 s | 2.527 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1 GiB | 0.467 s | 0.467 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 2988/2988 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 1.49 GiB | 0.119 s | 0.119 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 1.49 GiB | 0.043 s | 0.043 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3616/3616 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1.49 GiB | 1.346 s | 1.346 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| dsv41-flash-a2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1.49 GiB | 0.226 s | 0.226 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 2978/2978 |
| dsv41-flash-a2-traceB | c410543d | sparse | traceB-w2-5039.783, DP rank 0/2, 2× step time | 1.49 GiB | 1.253 s | 1.253 s | +0.0% / +0.0% / +0.0% | 0 ms | 189/189 | 2100/2100 |
| dsv41-flash-a2-traceB | c410543d | sparse | traceB-w3-3642.057, DP rank 0/2, 2× step time | 1.49 GiB | 0.314 s | 0.314 s | +0.0% / +0.0% / +0.0% | 0 ms | 185/185 | 1012/1012 |
| dsv41-flash-a2-traceB | c410543d | sparse | traceB-w4-6532.548, DP rank 0/2, 2× step time | 1.49 GiB | 1.654 s | 1.654 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 1583/1583 |
| dsv41-flash-a2-traceB | c410543d | sparse | traceB-w5-5106.553, DP rank 0/2, 2× step time | 1.49 GiB | 0.845 s | 0.845 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 2405/2405 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 0.5 GiB | 1.743 s | 1.743 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1536/1536 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 0.5 GiB | 0.046 s | 0.046 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3598/3598 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 1 GiB | 0.122 s | 0.122 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 1 GiB | 0.044 s | 0.044 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3611/3611 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1 GiB | 2.527 s | 2.527 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1 GiB | 0.467 s | 0.467 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 2988/2988 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 1.49 GiB | 0.119 s | 0.119 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 1.49 GiB | 0.043 s | 0.043 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3616/3616 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1.49 GiB | 1.346 s | 1.346 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| dsv41-flash-a2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1.49 GiB | 0.226 s | 0.226 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 2978/2978 |
| dsv41-flash-a2-traceB | e5515106 | sparse | traceB-w2-5039.783, DP rank 0/2, 2× step time | 1.49 GiB | 1.253 s | 1.253 s | +0.0% / +0.0% / +0.0% | 0 ms | 189/189 | 2100/2100 |
| dsv41-flash-a2-traceB | e5515106 | sparse | traceB-w3-3642.057, DP rank 0/2, 2× step time | 1.49 GiB | 0.314 s | 0.314 s | +0.0% / +0.0% / +0.0% | 0 ms | 185/185 | 1012/1012 |
| dsv41-flash-a2-traceB | e5515106 | sparse | traceB-w4-6532.548, DP rank 0/2, 2× step time | 1.49 GiB | 1.654 s | 1.654 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 1583/1583 |
| dsv41-flash-a2-traceB | e5515106 | sparse | traceB-w5-5106.553, DP rank 0/2, 2× step time | 1.49 GiB | 0.845 s | 0.845 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 2405/2405 |
| dsv41-flash-a3-traceB | e5515106 | dense | rfc71516-window | 1 GiB | 1.971 s | 1.971 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3298/3298 |
| dsv41-flash-a3-traceB | e5515106 | sparse | rfc71516-window | 0.5 GiB | 6.109 s | 6.109 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 4083/4083 |
| dsv41-flash-a3-traceB | e5515106 | sparse | rfc71516-window | 1 GiB | 1.971 s | 1.971 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3298/3298 |
| dsv41-flash-a3-traceB | e5515106 | sparse | rfc71516-window | 4 GiB | 0.496 s | 0.496 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3061/3061 |
| dsv41-flash-a3-traceB | e5515106 | sparse | thinking-w1-232.518 | 1 GiB | 103.779 s | 103.779 s | +0.0% / +0.0% / +0.0% | 0 ms | 114/114 | 33699/33699 |
| dsv41-flash-a3-traceB | e5515106 | sparse | traceB-w2-5039.783 | 1 GiB | 2.178 s | 2.178 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2342/2342 |
| dsv41-flash-a3-traceB | e5515106 | sparse | traceB-w3-3642.057 | 1 GiB | 0.754 s | 0.754 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1216/1216 |
| dsv41-flash-a3-traceB | e5515106 | sparse | traceB-w4-6532.548 | 1 GiB | 2.889 s | 2.889 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1655/1655 |
| dsv41-flash-a3-traceB | e5515106 | sparse | traceB-w5-5106.553 | 1 GiB | 2.056 s | 2.056 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 2667/2667 |
| dsv41-flash-a5-traceB | e5515106 | sparse | coder-w1-5524.408 | 0.5 GiB | 48.816 s | 48.816 s | +0.0% / +0.0% / +0.0% | 0 ms | 96/96 | 22269/22269 |
| dsv41-flash-a5-traceB | e5515106 | sparse | rfc71516-window | 0.5 GiB | 4.700 s | 4.700 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3810/3810 |
| dsv41-flash-a5-traceB | e5515106 | sparse | rfc71516-window | 4 GiB | 0.496 s | 0.496 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3061/3061 |
| dsv41-flash-a5-traceB | e5515106 | sparse | traceB-w2-5039.783 | 0.5 GiB | 4.055 s | 4.055 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2673/2673 |
| dsv41-flash-a5-traceB | e5515106 | sparse | traceB-w3-3642.057 | 0.5 GiB | 2.343 s | 2.343 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1426/1426 |
| dsv41-flash-a5-traceB | e5515106 | sparse | traceB-w4-6532.548 | 0.5 GiB | 5.616 s | 5.616 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1955/1955 |
| dsv41-flash-a5-traceB | e5515106 | sparse | traceB-w5-5106.553 | 0.5 GiB | 4.627 s | 4.627 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 3087/3087 |
| gemma3-27b-traceB | e5515106 | dense | rfc71516-window | 4 GiB | 4.910 s | 4.910 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3744/3744 |
| gemma3-27b-traceB | e5515106 | dense | rfc71516-window | 16 GiB | 0.263 s | 0.263 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3109/3109 |
| gemma3-27b-traceB | e5515106 | sparse | rfc71516-window | 2 GiB | 11.660 s | 11.660 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 4916/4916 |
| gemma3-27b-traceB | e5515106 | sparse | rfc71516-window | 4 GiB | 5.068 s | 5.068 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3748/3748 |
| gemma3-27b-traceB | e5515106 | sparse | rfc71516-window | 8 GiB | 1.518 s | 1.518 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3195/3195 |
| gemma3-27b-traceB | e5515106 | sparse | rfc71516-window | 16 GiB | 0.296 s | 0.296 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3079/3079 |
| gemma3-27b-traceB | e5515106 | sparse | traceA-w1-7135.313 | 4 GiB | 8.895 s | 8.895 s | +0.0% / +0.0% / +0.0% | 0 ms | 108/108 | 3239/3239 |
| gemma3-27b-traceB | e5515106 | sparse | traceB-w2-5039.783 | 4 GiB | 3.898 s | 3.898 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2618/2618 |
| gemma3-27b-traceB | e5515106 | sparse | traceB-w3-3642.057 | 4 GiB | 2.228 s | 2.228 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1389/1389 |
| gemma3-27b-traceB | e5515106 | sparse | traceB-w4-6532.548 | 4 GiB | 5.434 s | 5.434 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1742/1742 |
| gemma3-27b-traceB | e5515106 | sparse | traceB-w5-5106.553 | 4 GiB | 4.489 s | 4.489 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 2928/2928 |
| gpt-oss-120b-traceB | e5515106 | dense | rfc71516-window | 0.5 GiB | 4.102 s | 4.102 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3617/3617 |
| gpt-oss-120b-traceB | e5515106 | dense | rfc71516-window | 4 GiB | 0.194 s | 0.194 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3124/3124 |
| gpt-oss-120b-traceB | e5515106 | sparse | coder-w1-5524.408 | 0.5 GiB | 56.992 s | 56.992 s | +0.0% / +0.0% / +0.0% | 0 ms | 96/96 | 22761/22761 |
| gpt-oss-120b-traceB | e5515106 | sparse | rfc71516-window | 0.5 GiB | 3.902 s | 3.902 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3598/3598 |
| gpt-oss-120b-traceB | e5515106 | sparse | rfc71516-window | 1 GiB | 1.458 s | 1.458 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3156/3156 |
| gpt-oss-120b-traceB | e5515106 | sparse | rfc71516-window | 4 GiB | 0.297 s | 0.297 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3065/3065 |
| gpt-oss-120b-traceB | e5515106 | sparse | traceB-w2-5039.783 | 0.5 GiB | 3.509 s | 3.509 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2532/2532 |
| gpt-oss-120b-traceB | e5515106 | sparse | traceB-w3-3642.057 | 0.5 GiB | 1.426 s | 1.426 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1288/1288 |
| gpt-oss-120b-traceB | e5515106 | sparse | traceB-w4-6532.548 | 0.5 GiB | 5.302 s | 5.302 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1789/1789 |
| gpt-oss-120b-traceB | e5515106 | sparse | traceB-w5-5106.553 | 0.5 GiB | 3.813 s | 3.813 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 2812/2812 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 0.5 GiB | 3.527 s | 4.427 s | +25.5% / +18.0% / +19.5% | 1057 ms | 186/193 | 174/1825 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 0.5 GiB | 0.845 s | 1.304 s | +54.2% / +47.6% / +61.2% | 419 ms | 187/192 | 115/3599 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 1 GiB | 0.530 s | 0.833 s | +57.2% / +43.7% / +41.7% | 215 ms | 187/193 | 174/1317 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 1 GiB | 0.049 s | 0.049 s | -0.6% / -2.6% / +0.0% | 0 ms | 192/192 | 123/3573 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1 GiB | 5.713 s | 5.973 s | +4.5% / +3.5% / +0.5% | 180 ms | 190/193 | 67/1239 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1 GiB | 2.629 s | 3.089 s | +17.5% / +18.9% / +14.4% | 430 ms | 187/192 | 88/3117 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2 | 1.49 GiB | 0.131 s | 0.138 s | +5.4% / +5.6% / +0.0% | 0 ms | 190/193 | 174/1317 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2 | 1.49 GiB | 0.048 s | 0.048 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 123/3573 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1.49 GiB | 3.710 s | 3.989 s | +7.5% / +8.8% / +14.7% | 161 ms | 189/193 | 67/1239 |
| qwen3-next-dp2-traceB | c410543d | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1.49 GiB | 1.086 s | 1.272 s | +17.2% / +26.4% / +14.2% | 109 ms | 188/192 | 88/2993 |
| qwen3-next-dp2-traceB | c410543d | sparse | traceB-w2-5039.783, DP rank 0/2, 2× step time | 1.49 GiB | 3.047 s | 3.011 s | -1.2% / +0.8% / -1.6% | 51 ms | 181/189 | 54/2176 |
| qwen3-next-dp2-traceB | c410543d | sparse | traceB-w3-3642.057, DP rank 0/2, 2× step time | 1.49 GiB | 1.505 s | 1.788 s | +18.8% / +20.1% / +20.8% | 207 ms | 180/185 | 16/1053 |
| qwen3-next-dp2-traceB | c410543d | sparse | traceB-w4-6532.548, DP rank 0/2, 2× step time | 1.49 GiB | 3.526 s | 3.713 s | +5.3% / +5.4% / +7.3% | 192 ms | 179/184 | 13/1586 |
| qwen3-next-dp2-traceB | c410543d | sparse | traceB-w5-5106.553, DP rank 0/2, 2× step time | 1.49 GiB | 1.789 s | 2.046 s | +14.4% / +20.1% / +18.1% | 140 ms | 180/184 | 58/2449 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 0.5 GiB | 4.427 s | 4.427 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1975/1975 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 0.5 GiB | 1.304 s | 1.304 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3707/3707 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 1 GiB | 0.833 s | 0.833 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 1 GiB | 0.049 s | 0.049 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3573/3573 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1 GiB | 5.973 s | 5.973 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1 GiB | 3.089 s | 3.089 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3166/3166 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2 | 1.49 GiB | 0.138 s | 0.138 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1317/1317 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2 | 1.49 GiB | 0.048 s | 0.048 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3573/3573 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 0/2, 2× step time | 1.49 GiB | 3.989 s | 3.989 s | +0.0% / +0.0% / +0.0% | 0 ms | 193/193 | 1239/1239 |
| qwen3-next-dp2-traceB | e5515106 | sparse | rfc71516-window, DP rank 1/2, 2× step time | 1.49 GiB | 1.272 s | 1.272 s | +0.0% / +0.0% / +0.0% | 0 ms | 192/192 | 3023/3023 |
| qwen3-next-dp2-traceB | e5515106 | sparse | traceB-w2-5039.783, DP rank 0/2, 2× step time | 1.49 GiB | 3.011 s | 3.011 s | +0.0% / -0.0% / -0.0% | 0 ms | 189/189 | 2191/2191 |
| qwen3-next-dp2-traceB | e5515106 | sparse | traceB-w3-3642.057, DP rank 0/2, 2× step time | 1.49 GiB | 1.788 s | 1.788 s | +0.0% / +0.0% / +0.0% | 0 ms | 185/185 | 1065/1065 |
| qwen3-next-dp2-traceB | e5515106 | sparse | traceB-w4-6532.548, DP rank 0/2, 2× step time | 1.49 GiB | 3.713 s | 3.713 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 1590/1590 |
| qwen3-next-dp2-traceB | e5515106 | sparse | traceB-w5-5106.553, DP rank 0/2, 2× step time | 1.49 GiB | 2.046 s | 2.046 s | +0.0% / +0.0% / +0.0% | 0 ms | 184/184 | 2458/2458 |
| qwen3-next-traceB | e5515106 | dense | rfc71516-window | 1.5 GiB | 3.356 s | 3.356 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3369/3369 |
| qwen3-next-traceB | e5515106 | dense | rfc71516-window | 6 GiB | 0.721 s | 0.721 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3054/3054 |
| qwen3-next-traceB | e5515106 | sparse | coder-w1-5524.408 | 1.5 GiB | 24.997 s | 25.175 s | +0.7% / +1.1% / +1.0% | 0 ms | 96/96 | 18680/18696 |
| qwen3-next-traceB | e5515106 | sparse | rfc71516-window | 1 GiB | 6.063 s | 6.063 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3810/3810 |
| qwen3-next-traceB | e5515106 | sparse | rfc71516-window | 1.5 GiB | 3.983 s | 3.983 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3448/3448 |
| qwen3-next-traceB | e5515106 | sparse | rfc71516-window | 2 GiB | 2.738 s | 2.738 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3275/3275 |
| qwen3-next-traceB | e5515106 | sparse | rfc71516-window | 3 GiB | 1.629 s | 1.629 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3114/3114 |
| qwen3-next-traceB | e5515106 | sparse | rfc71516-window | 6 GiB | 0.717 s | 0.717 s | +0.0% / +0.0% / +0.0% | 0 ms | 385/385 | 3054/3054 |
| qwen3-next-traceB | e5515106 | sparse | thinking-w1-232.518 | 1.5 GiB | 180.996 s | 180.952 s | -0.0% / -0.0% / -0.0% | 13 ms | 114/114 | 27396/48955 |
| qwen3-next-traceB | e5515106 | sparse | traceB-w2-5039.783 | 1.5 GiB | 3.320 s | 3.320 s | +0.0% / +0.0% / +0.0% | 0 ms | 378/378 | 2412/2412 |
| qwen3-next-traceB | e5515106 | sparse | traceB-w3-3642.057 | 1.5 GiB | 1.536 s | 1.536 s | +0.0% / +0.0% / +0.0% | 0 ms | 370/370 | 1239/1239 |
| qwen3-next-traceB | e5515106 | sparse | traceB-w4-6532.548 | 1.5 GiB | 4.304 s | 4.304 s | +0.0% / +0.0% / +0.0% | 0 ms | 368/368 | 1683/1683 |
| qwen3-next-traceB | e5515106 | sparse | traceB-w5-5106.553 | 1.5 GiB | 3.539 s | 3.539 s | +0.0% / +0.0% / -0.0% | 0 ms | 368/368 | 2714/2714 |
