"""Load v4 provenance before invoking the existing BFCL exporter and evaluator."""

import sys
from pathlib import Path
import launch

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "multiturn_v2"))
import post_train

# Use the prior 16-thread baseline rather than the earlier historic comparison.
post_train.PRIOR = launch.HERE.parent / "direct_grpo/runs/seed42/initial"
if __name__ == "__main__":
    post_train.main()
