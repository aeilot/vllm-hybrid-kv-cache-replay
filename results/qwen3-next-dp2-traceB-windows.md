DP=2: each run pools both DP engines' requests; KV-limited time is the mean over engines.

| KV budget/rank | step-time scale | windows | packed: time KV-limited | Δ TTFT mean (across windows) | window min … max | Δ TTFT p90 (across windows) |
|---|---|---|---|---|---|---|
| 0.5 GiB | 1× | 5 | 49% (busier engine 60%) | -26.6% ± 2.2 | -33.5% … -21.3% | -25.3% ± 3.5 |
| 0.5 GiB | 2× | 5 | 63% (busier engine 72%) | -14.6% ± 0.8 | -16.7% … -12.4% | -13.5% ± 1.5 |
| 1 GiB | 1× | 5 | 12% (busier engine 20%) | -23.6% ± 6.1 | -35.1% … +0.1% | -23.9% ± 7.7 |
| 1 GiB | 2× | 5 | 41% (busier engine 49%) | -19.0% ± 3.2 | -31.3% … -14.0% | -16.7% ± 2.6 |
| 1.49 GiB | 1× | 5 | 1% (busier engine 2%) | -6.6% ± 5.0 | -26.3% … +0.0% | -9.5% ± 5.7 |
| 1.49 GiB | 2× | 5 | 29% (busier engine 36%) | -17.7% ± 2.3 | -22.4% … -9.9% | -15.6% ± 3.4 |
| 1.5 GiB | 1× | 5 | 1% (busier engine 2%) | -2.7% ± 1.3 | -7.1% … +0.0% | -9.0% ± 5.6 |
| 1.5 GiB | 2× | 5 | 29% (busier engine 36%) | -17.8% ± 3.0 | -24.7% … -7.8% | -16.9% ± 2.7 |
| 2 GiB | 1× | 5 | 0% (busier engine 0%) | -0.2% ± 0.2 | -0.8% … +0.0% | -0.8% ± 0.8 |
| 2 GiB | 2× | 5 | 19% (busier engine 26%) | -16.8% ± 1.7 | -22.7% … -13.3% | -14.4% ± 3.7 |
| 3 GiB | 1× | 5 | 0% (busier engine 0%) | -0.4% ± 0.2 | -0.9% … +0.0% | -0.2% ± 0.2 |
| 3 GiB | 2× | 5 | 5% (busier engine 7%) | -4.8% ± 2.7 | -14.3% … -0.7% | -4.6% ± 3.7 |
