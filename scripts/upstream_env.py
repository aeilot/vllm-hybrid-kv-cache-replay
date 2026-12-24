"""Bootstrap the reference vLLM source for CPU-only, in-process use.

Import this before any `vllm` module. Run with the reference revision on
PYTHONPATH and its Python dependencies (not the compiled extensions) installed.
"""
import os

# The stand-in HF config has a short context; only scheduler fields are read.
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

from vllm.config import (  # noqa: E402
    CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig)
from vllm.platforms import current_platform  # noqa: E402

# The CPU platform hook requires triton-cpu and only tunes worker settings; the
# scheduler, KV manager and planner used here do not depend on it.
type(current_platform).check_and_update_config = classmethod(lambda cls, cfg: None)

STAND_IN_MODEL = "facebook/opt-125m"


def make_vllm_config(block_size, max_num_seqs=128, max_num_batched_tokens=4096,
                     watermark=0.0, enable_prefix_caching=True, max_model_len=131072,
                     model=STAND_IN_MODEL):
    model_config = ModelConfig(model=model, dtype="float16", seed=0,
                               skip_tokenizer_init=True, max_model_len=max_model_len)
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len, enable_chunked_prefill=True,
        is_encoder_decoder=False, watermark=watermark)
    cache_config = CacheConfig(block_size=block_size, gpu_memory_utilization=0.9,
                               cache_dtype="auto",
                               enable_prefix_caching=enable_prefix_caching)
    return VllmConfig(scheduler_config=scheduler_config, model_config=model_config,
                      cache_config=cache_config, parallel_config=ParallelConfig())
