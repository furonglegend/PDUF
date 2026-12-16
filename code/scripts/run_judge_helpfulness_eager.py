"""Run the original helpfulness judge without CUDA-graph capture.

The original module and its prompts, sampling, position randomization, parsing,
and output schema remain unchanged. Eager execution avoids a vLLM 0.17.0
multi-GPU CUDA-graph failure observed for GPT-OSS on A100 GPUs. An absolute
local snapshot path can be supplied through the original --judge_model option.
"""

from functools import partial

from vllm import LLM
from tuning.evaluation import judge_helpfulness


judge_helpfulness.LLM = partial(LLM, enforce_eager=True, gpu_memory_utilization=0.85)


if __name__ == "__main__":
    judge_helpfulness.main()
