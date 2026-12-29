DP=2: each run pools both DP engines' requests; KV-limited time is the mean over engines.

| KV budget/rank | step-time scale | windows | packed: time KV-limited | Δ TTFT mean (across windows) | window min … max | Δ TTFT p90 (across windows) |
|---|---|---|---|---|---|---|
| 0.5 GiB | 1× | 5 | 20% (busier engine 31%) | -42.9% ± 9.2 | -63.0% … -10.5% | -38.9% ± 8.3 |
| 0.5 GiB | 2× | 5 | 49% (busier engine 59%) | -19.9% ± 1.4 | -23.2% … -15.6% | -18.0% ± 2.8 |
| 1 GiB | 1× | 5 | 0% (busier engine 0%) | -2.0% ± 1.8 | -9.2% … +0.1% | -4.1% ± 4.0 |
| 1 GiB | 2× | 5 | 22% (busier engine 29%) | -18.4% ± 1.9 | -25.2% … -14.4% | -16.5% ± 1.4 |
| 1.49 GiB | 1× | 5 | 0% (busier engine 0%) | -0.0% ± 0.0 | -0.0% … +0.0% | +0.0% ± 0.0 |
| 1.49 GiB | 2× | 5 | 11% (busier engine 17%) | -15.3% ± 0.6 | -17.2% … -13.3% | -18.4% ± 2.3 |
| 1.5 GiB | 1× | 5 | 0% (busier engine 0%) | -0.0% ± 0.0 | -0.0% … +0.0% | +0.0% ± 0.0 |
| 1.5 GiB | 2× | 5 | 11% (busier engine 16%) | -14.8% ± 1.1 | -17.2% … -11.8% | -16.6% ± 2.8 |
| 2 GiB | 1× | 5 | 0% (busier engine 0%) | +0.0% ± 0.0 | +0.0% … +0.0% | +0.0% ± 0.0 |
| 2 GiB | 2× | 5 | 1% (busier engine 1%) | -1.3% ± 0.9 | -4.8% … +0.0% | -0.3% ± 0.1 |
