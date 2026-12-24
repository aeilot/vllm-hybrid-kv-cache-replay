| model | layout | TP | groups (kind × layers) | padding layers | stride per block | slot waste per group | waste over all group slots |
|---|---|---|---|---|---|---|---|
| openai_gpt-oss-120b | BLHNC | 1 | swa×18, full×18 | 0 of 36 | 576 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | BLHNC | 2 | swa×18, full×18 | 0 of 36 | 288 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | BLHNC | 4 | swa×18, full×18 | 0 of 36 | 144 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | BLHNC | 8 | swa×18, full×18 | 0 of 36 | 72 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | LBHNC | 1 | swa×18, full×18 | 0 of 36 | 576 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | LBHNC | 2 | swa×18, full×18 | 0 of 36 | 288 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | LBHNC | 4 | swa×18, full×18 | 0 of 36 | 144 KiB | 0%, 0% | 0.0% |
| openai_gpt-oss-120b | LBHNC | 8 | swa×18, full×18 | 0 of 36 | 72 KiB | 0%, 0% | 0.0% |
| unsloth_gemma-3-27b-it | BLHNC | 1 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 1280 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | BLHNC | 2 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 640 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | BLHNC | 4 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 320 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | BLHNC | 8 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 160 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | LBHNC | 1 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 1280 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | LBHNC | 2 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 640 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | LBHNC | 4 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 320 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
| unsloth_gemma-3-27b-it | LBHNC | 8 | swa×9, swa×9, swa×9, swa×9, swa×8, swa×8, full×10 | 8 of 70 | 160 KiB | 10%, 10%, 10%, 10%, 20%, 20%, 0% | 11.4% |
