#!/usr/bin/env python3
"""Fit TFOpt to a study folder (or to separate files) and write the results, a run bundle and the regulatory readout.

Usage:
    python run_tfopt.py                                     # the synthetic example shipped with TFOpt
    python run_tfopt.py my_study                            # a study folder: data.xlsx and network/
    python run_tfopt.py --input1 input1.csv --input3 input3.csv --network network \\
        --time-unit min --value-type linear_fc --out results

A study folder declares the time unit and the kind of value in its meta sheet; with separate files they are required
options. Nothing is assumed about them. The time columns are named by their time. Give --ids (output of `ptmweave map --key`) if the GeneID of
separate files holds names, not accessions. Every other setting has the default of ``tfopt.api.RunConfig``.
"""
import argparse
from pathlib import Path

from tfopt import api
from tfopt.analysis import network_readout
from tfopt.bundle import check_bundle
from tfopt.examples import write_example_study


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("study", nargs="?", type=Path, default=None, help="study folder (data.xlsx and network/)")
    p.add_argument("--condition", default=None, help="condition of the study, if it has several")
    p.add_argument("--input1", type=Path, default=None, help="TF protein and phosphosite series CSV")
    p.add_argument("--input3", type=Path, default=None, help="mRNA series CSV")
    p.add_argument("--network", type=Path, default=None, help="ptmweave network folder (ptmweave-network/1)")
    p.add_argument("--ids", type=Path, default=None, help="output of `ptmweave map --key`")
    p.add_argument("--time-unit", default=None, help="unit of the time columns: s, min or h")
    p.add_argument("--value-type", default=None, help="linear_fc, log2_fc, intensity or log2_intensity")
    p.add_argument("--baseline", type=float, default=None, help="reference time of an intensity")
    p.add_argument("--out", type=Path, default=Path("tfopt_results"), help="results folder")
    p.add_argument("--n-starts", type=int, default=4, help="multistart starts (TFOpt's default is 64)")
    p.add_argument("--prediction-transform", choices=["clip", "none", "softplus"], default="clip")
    p.add_argument("--plots", action="store_true", help="also draw the per-target and fit-analysis plots")
    args = p.parse_args()
    inputs = (args.input1, args.input3, args.network)
    if args.study is None and all(x is None for x in inputs):
        args.study = write_example_study(args.out / "example_study")  # generated, not real data
    if args.study is None and (any(x is None for x in inputs) or args.time_unit is None or args.value_type is None):
        p.error("give a study folder, or --input1, --input3, --network, --time-unit and --value-type (or none, for the example)")

    config = api.RunConfig(study=args.study, condition=args.condition, input1=args.input1, input3=args.input3, network=args.network, ids=args.ids,
                           results_dir=args.out, time_unit=args.time_unit, value_type=args.value_type,
                           baseline=args.baseline,
                           n_starts=args.n_starts, prediction_transform=args.prediction_transform,
                           plots=args.plots, fit_analysis=args.plots)

    report = api.validate(config)
    for row in report.checks.itertuples():
        print(f"[{row.status}] {row.check} {row.detail}")
    if not report.ok:
        raise SystemExit("the inputs do not pass the checks")

    result = api.run(config, progress=lambda done, total, o: print(f"  start {done}/{total} finished"))
    print(f"best objective {result.best_objective:.8g} (start {result.selected_start}; "
          f"{'accepted' if result.accepted else 'NOT accepted'})")
    print(result.kkt.conditions.to_string(index=False))

    readout = args.out / "readout"
    readout.mkdir(exist_ok=True)
    for name, table in network_readout(args.out).items():
        table.to_csv(readout / f"{name}.csv", index=False)

    check = check_bundle(result.bundle)
    print(f"workbook {result.workbook}")
    print(f"run bundle {result.bundle} ({'valid' if check.ok else 'INVALID'})")
    print(f"readout tables in {readout}")


if __name__ == "__main__":
    main()
