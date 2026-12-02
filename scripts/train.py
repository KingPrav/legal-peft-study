"""Run one experiment.

Examples:
    python scripts/train.py --config configs/dev_mac.yaml
    python scripts/train.py --config configs/colab_t4.yaml --set method=dora --set rank=16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from legal_peft.config import load_config  # noqa: E402
from legal_peft.train import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML config file")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value (repeatable)")
    parser.add_argument("--results", help="Results JSONL path (default: <output_dir>/runs.jsonl)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    run(cfg, results_path=args.results)


if __name__ == "__main__":
    main()
