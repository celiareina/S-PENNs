from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path


FIGURE_CHOICES = ("all", "main", "diagnostics", "distribution", "results", "parameters")

FIGURES_BY_EXPERIMENT = {
    "chemical_motor": ("main", "diagnostics", "distribution"),
    "nonlinear_oscillator": ("main", "diagnostics", "distribution"),
    "viscoplastic_1d": ("results",),
    "viscoplastic_2d": ("results",),
    "ko": ("results", "parameters"),
    "kdv": ("results", "parameters"),
}


def build_parser(experiment: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate S-PENN comparison figures with one plotting command per example."
    )
    if experiment is None:
        parser.add_argument("--experiment", required=True, choices=tuple(FIGURES_BY_EXPERIMENT))
    else:
        parser.set_defaults(experiment=experiment)
    parser.add_argument(
        "--figure",
        default="all",
        choices=FIGURE_CHOICES if experiment is None else ("all", *FIGURES_BY_EXPERIMENT[experiment]),
        help="Figure group to regenerate. Defaults to all figures for the selected example.",
    )
    if experiment not in ("ko", "kdv"):
        parser.add_argument(
            "--results-root",
            type=Path,
            default=None,
            help="Optional UQ results root for nonlinear oscillator or viscoplastic plots.",
        )
    parser.add_argument(
        "--epinn-path",
        type=Path,
        default=None,
        help="Optional inverse-problem S-PENNs .mat results path.",
    )
    parser.add_argument(
        "--hmc-path",
        type=Path,
        default=None,
        help="Optional inverse-problem HMC .mat results path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional inverse-problem state comparison output path.",
    )
    parser.add_argument(
        "--param-output",
        type=Path,
        default=None,
        help="Optional inverse-problem parameter comparison output path.",
    )
    return parser


def _selected_figures(args: argparse.Namespace) -> tuple[str, ...]:
    valid = FIGURES_BY_EXPERIMENT[args.experiment]
    if args.figure == "all":
        return valid
    if args.figure not in valid:
        valid_text = ", ".join(("all", *valid))
        raise SystemExit(
            f"--figure {args.figure!r} is not valid for --experiment {args.experiment!r}. "
            f"Use one of: {valid_text}."
        )
    return (args.figure,)


def _flatten_replot_results(replot_results: Iterable[tuple[str, Sequence[Path]]]) -> list[Path]:
    outputs: list[Path] = []
    for _source_label, paths in replot_results:
        outputs.extend(Path(path) for path in paths)
    return outputs


def _run_ode(args: argparse.Namespace) -> list[Path]:
    from spenns.plot.result_files import discover_uq_results

    if args.experiment == "chemical_motor":
        from spenns.experiments.chemical_motor.config import RESULTS_DIR as results_dir
        from spenns.experiments.chemical_motor.plot import comparison, diagnostics, distributions
    else:
        from spenns.experiments.nonlinear_oscillator.config import RESULTS_DIR as results_dir
        from spenns.experiments.nonlinear_oscillator.plot import comparison, diagnostics, distributions

    selected_figures = _selected_figures(args)
    results_root = (args.results_root or results_dir).resolve()
    uq_paths = discover_uq_results(results_root)
    if not uq_paths:
        raise FileNotFoundError(f"No UQ result artifacts found under {results_root}.")

    outputs: list[Path] = []
    if "main" in selected_figures:
        outputs.extend(_flatten_replot_results(comparison.replot_comparison_collection(uq_paths=uq_paths)))
    if "diagnostics" in selected_figures:
        outputs.extend(_flatten_replot_results(diagnostics.replot_diagnostics_collection(uq_paths=uq_paths)))
    if "distribution" in selected_figures:
        outputs.extend(
            _flatten_replot_results(
                distributions.replot_distribution_comparison_collection(uq_paths=uq_paths)
            )
        )

    return outputs


def _run_inverse(args: argparse.Namespace) -> list[Path]:
    if args.experiment == "ko":
        from spenns.experiments.inverse.ko.plot import comparison
    else:
        from spenns.experiments.inverse.kdv.plot import comparison

    selected = _selected_figures(args)
    epinn_path = (args.epinn_path or comparison.DEFAULT_EPINN_RESULTS).resolve()
    hmc_path = (args.hmc_path or comparison.DEFAULT_HMC_RESULTS).resolve()
    summaries = (comparison.load_summary(hmc_path), comparison.load_summary(epinn_path))
    outputs = []
    if "results" in selected:
        output_path = (args.output or comparison.DEFAULT_OUTPUT).resolve()
        outputs.append(comparison.plot_results(summaries, output_path))
    if "parameters" in selected:
        output_path = (args.param_output or comparison.DEFAULT_PARAM_OUTPUT).resolve()
        outputs.append(comparison.plot_parameters(summaries, output_path))
    return outputs


def _print_generated_outputs(outputs: Sequence[Path]) -> None:
    if not outputs:
        print("No plot files were generated.")
        return
    print("Generated or updated plot file(s):")
    for output in outputs:
        print(f"  - {output}")


def _run_viscoplastic_2d(args: argparse.Namespace) -> list[Path]:
    from spenns.experiments.viscoplastic_2d.plot.trajectory_predictions import DEFAULT_RESULTS_ROOT, render

    _selected_figures(args)
    return render((args.results_root or DEFAULT_RESULTS_ROOT).resolve())


def _run_viscoplastic_1d(args: argparse.Namespace) -> list[Path]:
    from spenns.experiments.viscoplastic_1d.plot.comparison import DEFAULT_RESULTS_ROOT, render_comparison

    _selected_figures(args)
    return render_comparison((args.results_root or DEFAULT_RESULTS_ROOT).resolve())


def main(argv: list[str] | None = None, *, experiment: str | None = None) -> int:
    args = build_parser(experiment).parse_args(argv)
    runners = {
        "chemical_motor": _run_ode,
        "nonlinear_oscillator": _run_ode,
        "viscoplastic_1d": _run_viscoplastic_1d,
        "viscoplastic_2d": _run_viscoplastic_2d,
        "ko": _run_inverse,
        "kdv": _run_inverse,
    }
    outputs = runners[args.experiment](args)
    _print_generated_outputs(outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
