"""The ``tfopt`` command: subcommands for running, checking and post-processing TFOpt (as the ``kinopt`` command).

``tfopt run`` fits the model (the same as ``tfopt-local``), ``tfopt validate`` checks the inputs. Every subcommand
calls the library functions of ``tfopt.api`` (and the other ``tfopt`` modules); see ``tfopt <subcommand> --help``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_RUN_OPTIONS = {
    # option: (RunConfig field, type)
    '--input1': ('input1', Path), '--input3': ('input3', Path), '--network': ('network', Path),
    '--ids': ('ids', Path), '--time-unit': ('time_unit', str), '--value-type': ('value_type', str),
    '--baseline': ('baseline', str), '--input4': ('input4', Path),
    '--results-dir': ('results_dir', Path), '--method': ('method', str), '--n-starts': ('n_starts', int),
    '--jitter-scale': ('jitter_scale', float), '--start-seed': ('start_seed', int), '--seed': ('seed', int),
    '--loss-type': ('loss_type', int), '--lower-bound': ('lower_bound', float),
    '--upper-bound': ('upper_bound', float), '--prediction-transform': ('prediction_transform', str),
    '--tf-protein-source': ('tf_protein_source', str), '--ms-alignment': ('ms_alignment', str),
    '--n-jobs': ('n_jobs', int),
}


_INPUT_OPTIONS = ('--input1', '--input3', '--network', '--ids', '--time-unit', '--value-type', '--baseline', '--input4')
_HELP = {
    '--network': 'ptmweave network folder (ptmweave-network/1); its tf->gene edges are fitted',
    '--ids': 'output of `ptmweave map ids_input.csv --key key`, when GeneID holds names',
    '--time-unit': 'unit of the time columns: s, min or h (or input1=min,input3=h)',
    '--value-type': 'linear_fc, log2_fc, intensity or log2_intensity (or input1=...,input3=...)',
    '--baseline': "reference time of an intensity, in the file's time unit",
    '--input4': 'refused: convert the legacy edge table with `tfopt convert-input4`',
}


def _add_study(p):
    p.add_argument('study', nargs='?', type=Path, default=None,
                   help='study folder: data.xlsx (sheets mrna, protein, phospho, meta) and network/')
    p.add_argument('--condition', default=None, help='condition of the study to fit (needed if it has several)')
    p.add_argument('--fill-gaps', action='store_true',
                   help='fill a missing protein or phosphosite value between two measured times by interpolation')
    p.add_argument('--tf-data-fallback', choices=('drop', 'error', 'drop_targets'), default=None,
                   help='a TF without any series: drop its edges (default), stop (error), or leave out every target '
                        'that loses a TF (drop_targets)')
    p.add_argument('--baseline-share', action='store_true',
                   help='fit a baseline share per target: the part of its mRNA that does not change')


def _config(args, given):
    """The configuration of a command: a study folder, or config.toml; with the options given."""
    from tfopt import api
    if args.condition is not None:
        given['condition'] = args.condition
    if args.fill_gaps:
        given['fill_gaps'] = True
    if getattr(args, 'tf_data_fallback', None) is not None:
        given['tf_data_fallback'] = args.tf_data_fallback
    if getattr(args, 'baseline_share', False):
        given['baseline_share'] = True
    if args.study is not None and args.config is None:
        return api.load_study(args.study, **given)
    if args.study is not None:
        given['study'] = args.study
    return api.load_config(args.config, **given)


def _add_config(p):
    p.add_argument('--config', type=Path, default=None,
                   help='config.toml to read (default: TFOPT_CONFIG, else the config.toml of the clone)')


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``tfopt`` command."""
    from tfopt import __version__
    from tfopt.api import MS_ALIGNMENTS, TF_PROTEIN_SOURCES
    from tfopt.local.opt.optrun import METHODS
    parser = argparse.ArgumentParser(prog='tfopt', description=__doc__.splitlines()[0])
    parser.add_argument('--version', action='version', version=f'tfopt {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('run', help='fit the model to a study folder (or to separate files named by options or config.toml)')
    _add_study(p)
    _add_config(p)
    choices = {'--method': list(METHODS), '--prediction-transform': ['clip', 'none', 'softplus'],
               '--loss-type': list(range(7)), '--tf-protein-source': list(TF_PROTEIN_SOURCES),
               '--ms-alignment': list(MS_ALIGNMENTS)}
    for opt, (field, typ) in _RUN_OPTIONS.items():
        p.add_argument(opt, type=typ, default=None, choices=choices.get(opt),
                       help=_HELP.get(opt, f'overrides `{field}` of config.toml'))
    p.add_argument('--no-plots', action='store_true', help='skip the plots and fit-analysis figures')
    p.add_argument('--no-fit-analysis', action='store_true', help='skip the fit-analysis figures')
    p.add_argument('--no-report', action='store_true', help='skip grouping the outputs, LaTeX tables and report.html')
    p.add_argument('--no-bundle', action='store_true', help='skip the run bundle (<results>/<name>.tfopt.zip)')

    p = sub.add_parser('bundle', help='write a run bundle from a results folder, or check one (--check)')
    p.add_argument('path', type=Path, help='results folder (or, with --check, a bundle folder or .zip)')
    p.add_argument('--check', action='store_true', help='validate a bundle against the contract and its hashes')
    p.add_argument('--out', type=Path, default=None, help='bundle folder to write (default <results>.tfopt)')
    p.add_argument('--zip', action='store_true', help='also write <bundle>.zip')
    p.add_argument('--max-input-mb', type=float, default=50.0,
                   help='inputs larger than this are referenced by sha256, not copied (default 50)')

    p = sub.add_parser('validate', help='check a study folder (or separate input files) before a run')
    _add_study(p)
    _add_config(p)
    for name in _INPUT_OPTIONS:
        p.add_argument(name, type=_RUN_OPTIONS[name][1], default=None, help=_HELP.get(name))

    p = sub.add_parser('ids-input', help='write the entity table for `ptmweave map` from a study folder or data files')
    p.add_argument('study', nargs='?', type=Path, default=None,
                   help='study folder: writes its ids_input.csv (as `phoskintime study map` does)')
    p.add_argument('--input1', type=Path, default=None)
    p.add_argument('--input3', type=Path, default=None)
    p.add_argument('--input4', type=Path, default=None, help='a legacy edge table whose names need ids too')
    p.add_argument('--out', type=Path, default=None, help='default: ids_input.csv, in the study folder if one is given')

    p = sub.add_parser('convert-input4', help='write a legacy input4.csv (Source, Target) as a ptmweave-network/1 folder')
    p.add_argument('input4', type=Path)
    p.add_argument('--out', type=Path, required=True, help='network folder to write (must not exist)')
    p.add_argument('--ids', type=Path, default=None, help=_HELP['--ids'])
    p.add_argument('--licence', default=None, help='licence of the edges (default: recorded as unknown)')
    p.add_argument('--redistributable', action='store_true',
                   help='the licence allows redistribution, so run bundles may copy the network (needs --licence)')

    p = sub.add_parser('example', help='write the synthetic example study folder (data.xlsx, network/, tfopt.toml)')
    p.add_argument('folder', type=Path)
    p.add_argument('--separate-files', action='store_true',
                   help='write the inputs as separate files (config.toml, two CSV files, a network) instead')
    p.add_argument('--n-starts', type=int, default=4)

    p = sub.add_parser('app', help='start the guided GUI (the same as tfopt-app)')
    p.add_argument('app_args', nargs=argparse.REMAINDER, help='options of tfopt-app')

    def readout_options(p):
        p.add_argument('results_dir', type=Path)
        p.add_argument('--input1', type=Path, default=None, help='input1 as the run read it (default: <results>/inputs/input1.csv, as recorded)')
        p.add_argument('--input3', type=Path, default=None, help='input3 as the run read it (default: <results>/inputs/input3.csv, as recorded)')
        p.add_argument('--early', type=int, default=3, help='number of early time points (default 3)')
        p.add_argument('--late', type=int, default=3, help='number of late time points (default 3)')
        p.add_argument('--bound-tol', type=float, default=1e-6, help='tolerance of the at-bound flags (default 1e-6)')
        p.add_argument('--renormalize-alpha', action='store_true',
                       help='redistribute the remaining alpha mass after a TF removal (no refitting)')

    p = sub.add_parser('readout', help='regulatory readout of a results folder: every analysis table as CSV')
    readout_options(p)
    p.add_argument('--out', type=Path, default=None, help='output folder (default <results_dir>/readout)')

    p = sub.add_parser('figures', help='readout figures (TF load, dominance, knockouts, signed edges, fit)')
    readout_options(p)
    p.add_argument('--readout-dir', type=Path, default=None,
                   help='read the tables of `tfopt readout` from this folder instead of recomputing them')
    p.add_argument('--out', type=Path, default=None, help='output folder (default <results_dir>/figures)')
    p.add_argument('--formats', nargs='+', default=['png', 'svg'], choices=['png', 'svg', 'pdf'])
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--top-n', type=int, default=25)

    p = sub.add_parser('network', help='interactive TF -> mRNA network as a self-contained HTML (needs gravis)')
    readout_options(p)
    p.add_argument('--out', type=Path, default=None, help='HTML to write (default <results_dir>/tfopt_network.html)')
    p.add_argument('--mode', choices=['contribution', 'alpha', 'knockout'], default='contribution')
    p.add_argument('--min-alpha', type=float, default=0.0)
    p.add_argument('--edge-labels', action='store_true')

    p = sub.add_parser('similarity', help='Fréchet distance between observed and estimated series per target')
    p.add_argument('results_dir', type=Path)
    p.add_argument('--out', type=Path, default=None, help='CSV to write (default <results_dir>/curve_similarity.csv;'
                                                          ' the summary goes next to it, *_summary.csv)')
    p.add_argument('--raw-time', action='store_true', help='use minutes instead of time normalized to [0, 1]')

    p = sub.add_parser('diagram', help='model diagrams: TF contributions and constraints (needs Graphviz and pydot)')
    _add_study(p)
    _add_config(p)
    p.add_argument('--out', type=Path, default=Path('.'), help='output folder (default: the working directory)')
    p.add_argument('--psites', default='0,2', help='comma-separated illustrative site counts, one per TF')
    p.add_argument('--format', default='png', choices=['png', 'svg', 'pdf'])
    p.add_argument('--dpi', type=int, default=300)
    return parser


def _ids_input(args) -> int:
    import pandas as pd
    from tfopt.processing.ids import KEY, ids_input
    if args.study is not None:
        from tfopt.processing.study import IDS, IDS_INPUT, entities, study_root
        try:
            root, table = study_root(args.study), entities(args.study)
        except (ValueError, OSError) as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 2
        out = args.out or root / IDS_INPUT
        table.to_csv(out, index=False)
        print(f'{len(table)} entities in {out}; next: ptmweave map {out} -o {out.parent / IDS}')
        return 0
    args.out = args.out or Path('ids_input.csv')
    paths = [p for p in (args.input1, args.input3, args.input4) if p is not None]
    if not paths:
        print('error: name a study folder, or at least one of --input1, --input3 and --input4', file=sys.stderr)
        return 2
    table = ids_input(*(pd.read_csv(p, dtype=str) for p in paths))
    table.to_csv(args.out, index=False)
    print(f'{len(table)} entities in {args.out}; next: ptmweave map {args.out} --key {KEY} -o ids.csv')
    return 0


def _convert_input4(args) -> int:
    from tfopt.processing.ptmweave_net import convert_input4
    try:
        result = convert_input4(args.input4, args.out, ids=args.ids, licence=args.licence,
                                redistributable=args.redistributable)
    except (ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    for r in result['unresolved'].itertuples():
        print(f'left out: {r.input}: {r.status} ({r.reason})')
    print(f"{result['edges']} tf->gene edges in {result['folder']}")
    return 0


def _example(args) -> int:
    from tfopt.examples import write_example, write_example_study
    if args.separate_files:
        cfg = write_example(args.folder, n_starts=args.n_starts)
        print(f'example project in {args.folder}: run it with `tfopt run --config {cfg}`')
        return 0
    folder = write_example_study(args.folder, n_starts=args.n_starts)
    print(f'example study in {folder}: run it with `tfopt run {folder}`')
    return 0


def _app(args) -> int:
    from tfopt.app.__main__ import main as app_main
    return app_main(args.app_args)


def _tables(args):
    from tfopt.analysis import network_readout
    tables = network_readout(args.results_dir, input1=args.input1, input3=args.input3, bound_tol=args.bound_tol,
                             n_early=args.early, n_late=args.late, renormalize=args.renormalize_alpha)
    for warning in tables['warnings']['warning']:
        print(f'warning: {warning}')
    return tables


def _readout(args) -> int:
    out = args.out or args.results_dir / 'readout'
    out.mkdir(parents=True, exist_ok=True)
    for name, table in _tables(args).items():
        table.to_csv(out / f'{name}.csv', index=False)
    print(f'readout tables in {out}')
    return 0


def _figures(args) -> int:
    import pandas as pd
    from tfopt.fitanalysis.figures import make_figures
    if args.readout_dir is not None:
        names = ['regulatory_load', 'target_dominant_regulators', 'knockout_effects', 'edge_contributions',
                 'fit_quality']
        tables = {n: pd.read_csv(args.readout_dir / f'{n}.csv') for n in names}
    else:
        tables = _tables(args)
    out = args.out or args.results_dir / 'figures'
    files = make_figures(tables, out, args.formats, args.dpi, args.top_n)
    print(f'{len(files)} figures in {out}')
    return 0


def _network(args) -> int:
    from tfopt.fitanalysis.networks import build_network, render_gravis
    tables = _tables(args)
    graph = build_network(tables['edge_contributions'], tables['knockout_effects'], mode=args.mode,
                          min_alpha=args.min_alpha)
    try:
        page = render_gravis(graph, edge_labels=args.edge_labels)
    except ImportError:
        print('error: the interactive network needs gravis: pip install "tfopt[viz]" (in a clone: pixi run -e viz tfopt network ...)', file=sys.stderr)
        return 1
    out = args.out or args.results_dir / 'tfopt_network.html'
    out.write_text(page, encoding='utf-8')
    print(f'network in {out}')
    return 0


def _similarity(args) -> int:
    from tfopt.analysis import curve_similarity, load_run
    run = load_run(args.results_dir)
    out = args.out or args.results_dir / 'curve_similarity.csv'
    rows = curve_similarity(run.observed, run.estimated, run.time_points, normalize_time=not args.raw_time)
    rows.to_csv(out, index=False)
    rows.attrs['summary'].to_csv(out.with_name(out.stem + '_summary.csv'), index=False)
    print(f'curve similarity in {out}')
    return 0


def _diagram(args) -> int:
    from tfopt.analysis.diagrams import make_tfopt_constraints_graph_dot, make_tfopt_diagram_dot
    config = _config(args, {})
    counts = [int(n) for n in args.psites.split(',')]
    options = dict(tf_psites=counts, n_tfs=len(counts), lower_bound=config.lower_bound,
                   upper_bound=config.upper_bound, dpi=args.dpi)
    for function, name in [(make_tfopt_diagram_dot, 'tfopt_diagram'),
                           (make_tfopt_constraints_graph_dot, 'tfopt_constraints')]:
        try:
            function(str(args.out / f'{name}.{args.format}'), fmt=args.format, **options)
        except RuntimeError as exc:  # Graphviz or pydot missing (optional viz extras)
            print(f'error: {exc}', file=sys.stderr)
            return 1
    print(f'diagrams in {args.out}')
    return 0


def _run(args) -> int:
    from tfopt import api
    overrides = {field: getattr(args, opt.lstrip('-').replace('-', '_')) for opt, (field, _) in _RUN_OPTIONS.items()}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.update(plots=not args.no_plots, fit_analysis=not args.no_fit_analysis, report=not args.no_report,
                     bundle=not args.no_bundle)
    try:
        config = _config(args, overrides)
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    try:
        result = api.run(config)
    except api.InputError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(f'best objective {result.best_objective:.10g} (start {result.selected_start}; '
          f"{'accepted' if result.accepted else 'NOT accepted'}); results in {result.results_dir}")
    if result.bundle is not None:
        print(f'run bundle: {result.bundle}')
    return 0 if result.success else 1


def _bundle(args) -> int:
    from tfopt.bundle import check_bundle, make_bundle
    if args.check:
        report = check_bundle(args.path)
        for w in report.warnings:
            print(f'warning: {w}')
        for e in report.errors:
            print(f'error: {e}')
        print(f"{args.path}: {'ok' if report.ok else 'INVALID'} ({len(report.errors)} errors)")
        return 0 if report.ok else 1
    out = make_bundle(args.path, out_dir=args.out, zip=args.zip, max_input_bytes=int(args.max_input_mb * 2 ** 20))
    print(f'run bundle: {out}')
    return 0


def _validate(args) -> int:
    from tfopt import api
    given = {_RUN_OPTIONS[o][0]: getattr(args, _RUN_OPTIONS[o][0]) for o in _INPUT_OPTIONS}
    try:
        config = _config(args, {k: v for k, v in given.items() if v is not None})
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    report = api.validate(config)
    for row in report.checks.itertuples():
        print(f'[{row.status:7s}] {row.check}' + (f' ({row.count})' if row.count else '')
              + (f': {row.detail}' if row.detail else ''))
    return 0 if report.ok else 1


def main(argv=None) -> int:
    """Entry point of the ``tfopt`` command; returns the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['app']:  # pass every option through to tfopt-app (argparse REMAINDER drops leading options)
        from tfopt.app.__main__ import main as app_main
        return app_main(argv[1:])
    args = build_parser().parse_args(argv)
    return {'run': _run, 'validate': _validate, 'bundle': _bundle, 'readout': _readout, 'figures': _figures,
            'network': _network, 'similarity': _similarity, 'diagram': _diagram, 'example': _example,
            'ids-input': _ids_input, 'convert-input4': _convert_input4,
            'app': _app}[args.command](args)


def console_main() -> None:
    """Console script ``tfopt``: `main` with a clean exit (``tfopt._exit.run_and_exit``)."""
    from tfopt._exit import run_and_exit
    run_and_exit(main)

if __name__ == '__main__':
    console_main()
