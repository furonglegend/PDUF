import os

import tuning.config as C

C.HF_MODEL_MAP["qwen2.5-7B"] = "/98/fr_hs_ext/base_qwen"

import tuning.training.config_training as CT
import tuning.run_sft as R

s = int(os.environ["SEED"])
R.TrainingArgumentsConfig = lambda **kw: CT.TrainingArgumentsConfig(**{**kw, "seed": s})
R.LoraConfig = lambda **kw: CT.LoraConfig(**{**kw, "random_state": s})
R.main()
