import os

import tuning.training.config_training as CT
import tuning.run_dpo as R

s = int(os.environ["SEED"])
R.DPOTrainingConfig = lambda **kw: CT.DPOTrainingConfig(**{**kw, "seed": s})
R.LoraConfig = lambda **kw: CT.LoraConfig(**{**kw, "random_state": s})
R.main()
