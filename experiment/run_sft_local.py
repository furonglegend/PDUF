import sys
import tuning.config as C
C.HF_MODEL_MAP["qwen2.5-7B"] = "/98/fr_hs_ext/base_qwen"
import tuning.run_sft as R
R.main()
