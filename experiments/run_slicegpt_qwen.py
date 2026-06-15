# run_slicegpt_qwen.py
#
# Drop this file next to the original run_slicegpt.py inside the
# TransformerCompression/experiments/ directory.
#
# Usage:
#   python run_slicegpt_qwen.py \
#       --model Qwen/Qwen2.5-1.5B-Instruct \
#       --sparsity 0.25 \
#       --device cuda:0 \
#       --save-dir ./sliced_qwen2.5_1.5b \
#       --eval-baseline \
#       --no-wandb
#
# The only difference from run_slicegpt.py is the import of qwen2_adapter
# at the top.  That single import is enough — the ModelAdapter.from_model()
# discovery mechanism will find Qwen2ModelAdapter automatically once it is
# a registered subclass of ModelAdapter.

import logging
import os
import sys

# ── Make sure slicegpt package is importable ──────────────────────────────
# Adjust this path if your layout is different.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ── CRITICAL: import the Qwen2 adapter BEFORE anything calls from_model() ─
# This registers Qwen2ModelAdapter as a subclass of ModelAdapter so the
# discovery loop in ModelAdapter.from_model() can find it.
from qwen2_adapter import Qwen2ModelAdapter  # noqa: F401  (import for side-effect)

# ── Now import and run the standard slicegpt experiment ───────────────────
from run_slicegpt import process_slicing_args, slicing_arg_parser, slicing_main
from slicegpt import utils

if __name__ == "__main__":
    utils.configure_logging(log_to_console=True, log_to_file=False, level=logging.INFO)
    os.environ["WANDB__SERVICE_WAIT"] = "300"

    args = slicing_arg_parser()
    process_slicing_args(args)
    slicing_main(args)
