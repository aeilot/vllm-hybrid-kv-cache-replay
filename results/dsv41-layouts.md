# DeepSeek-V4.1-Flash KV layouts on Ascend

Computed by `scripts/dsv4_layout.py` with vllm-ascend 9d4d8d8's own spec factories, grouping (`group_cache_specs`) and slot placement (`_get_worker_layer_tuples`). Inputs: the published DeepSeek-V4.1-Flash `config.json`, 128-token blocks, backbone only (draft layers left out). The physical layout does not depend on TP, because the MLA caches have one KV head.

## A3 (BF16 KV)

A block ID reserves one page in each physical slot: 540928 B (528.25 KiB) per block ID.

| Slot | Page | Members (kind: unpadded KiB) |
|---|---|---|
| 0 | 128 KiB | 1× mla 64, 1× mla 8.125, 1× compressor_state 128, 10× swa 128 |
| 1 | 128 KiB | 1× mla 64, 1× mla 8.125, 1× compressor_state 128, 10× swa 128 |
| 2 | 128 KiB | 1× mla 64, 1× mla 8.125, 1× compressor_state 128, 10× swa 128 |
| 3 | 144.25 KiB | 1× mla 128, 1× mla 16.25, 10× swa 128 |

| Scheduler group | Layers | Bytes per block | Share of a block ID used |
|---|---|---|---|
| mla | 8 | 360.625 KiB | 68% |
| compressor_state | 3 | 384 KiB | 73% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |
| swa | 4 | 512 KiB | 97% |

## A5 (packed FP8/FP4 KV)

A block ID reserves one page in each physical slot: 462848 B (452 KiB) per block ID.

| Slot | Page | Members (kind: unpadded KiB) |
|---|---|---|
| 0 | 128 KiB | 1× mla 20, 1× mla 4.25, 1× compressor_state 128, 10× swa 68 |
| 1 | 128 KiB | 1× mla 20, 1× mla 4.25, 1× compressor_state 128, 10× swa 68 |
| 2 | 128 KiB | 1× mla 20, 1× mla 4.25, 1× compressor_state 128, 10× swa 68 |
| 3 | 68 KiB | 1× mla 40, 2× mla 8.5, 10× swa 68 |

| Scheduler group | Layers | Bytes per block | Share of a block ID used |
|---|---|---|---|
| mla | 9 | 129.75 KiB | 29% |
| compressor_state | 3 | 384 KiB | 85% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |
| swa | 4 | 272 KiB | 60% |

The RFC's 360.625 KiB is the A3 MLA group (long KV + indexer of the four KV-source layers). Its 256 KiB group corresponds to two BF16 SWA layers. vllm-ascend 9d4d8d8 instead puts four SWA layers in each group (512 KiB), so the RFC numbers likely come from a revision that grouped differently.
