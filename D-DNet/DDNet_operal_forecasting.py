#!/usr/bin/env python
"""Run continuous D-DNet forecasting with periodic DANet assimilation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from forecast import run_prednet
from run_config import parse_time, script_config


def main():
    config = script_config(__doc__)
    start = parse_time(config["start_test"])
    end = parse_time(config["end_test"])
    if start > end:
        raise ValueError("The start date must precede or equal the end date.")
    if config["da_freq"] <= 0:
        raise ValueError("The assimilation interval (da_freq) must be positive.")
    run_prednet(config, [(start, end)], config["path_out_oper"], assimilate=True)


if __name__ == "__main__":
    main()
