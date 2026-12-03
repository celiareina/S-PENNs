from __future__ import annotations

import argparse
import importlib
import os


INVERSE_MODULES = {
    "ko": "spenns.experiments.inverse.ko.run",
    "kdv": "spenns.experiments.inverse.kdv.run",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run packaged S-PENN inverse problem examples.")
    parser.add_argument("--problem", required=True, choices=tuple(INVERSE_MODULES))
    parser.add_argument("--method", choices=("epinet", "hmc"), default="epinet")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _set_seed_environment(seed: int | None) -> None:
    if seed is None:
        return
    seed_text = str(int(seed))
    os.environ["SPENNS_GLOBAL_SEED"] = seed_text
    os.environ["NEURALUQ_RANDOM_SEED"] = seed_text


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _set_seed_environment(args.seed)
    module = importlib.import_module(INVERSE_MODULES[args.problem])
    module.main(args.method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
