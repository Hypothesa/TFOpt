"""TFOpt over one study folder, as one class with plain methods (the twin of ``kinopt.KinOpt``)::

    from tfopt import TFOpt
    tfs = TFOpt("my_study").fit(n_starts=8)     # api.run(api.load_study("my_study", n_starts=8))
    tfs.load()                                    # regulatory_load of fitanalysis.regulatory.analyze
    tfs.plot_load(top=10)

Each method calls the existing function and returns what it returns: tables as DataFrames, figures as matplotlib
Figures, files as Paths. Nothing is computed here. A folder whose ``results_tfopt/`` already holds a result opens on it.
"""
from __future__ import annotations

from pathlib import Path


class TFOpt:
    """A study folder and its TFOpt result.

    Args:
        study_folder (str | Path): The PhosKinTime study folder (``data.xlsx``, ``network/``; ``tfopt.toml``).
        condition (str | None): The condition to fit; required when the data have several.
    """

    def __init__(self, study_folder, condition=None):
        from tfopt.processing.study import study_root
        self.study = study_root(study_folder)
        self.condition = condition
        self.result = None      # the RunResult of .fit() in this session; None when opened on an earlier result
        self._results_dir = None
        self._tables = None
        self._bundle_tables = None

    def __repr__(self):
        state = "fitted" if self.has_result else "no result"
        return f"TFOpt({str(self.study)!r}, condition={self.condition!r}): {state}"

    def config(self, **settings):
        """The RunConfig of the folder: ``api.load_study(folder, condition=..., **settings)``."""
        from tfopt import api
        if self.condition is not None:
            settings.setdefault("condition", self.condition)
        return api.load_study(self.study, **settings)

    @property
    def results_dir(self) -> Path:
        """The results folder: that of the last fit, else the folder's default (``<study>/results_tfopt``)."""
        return self._results_dir or self.config().results_dir

    @property
    def has_result(self) -> bool:
        """The results folder holds a finished run (its workbook and run_config.json)."""
        d = self.results_dir
        return (d / "run_config.json").is_file() and any(d.glob("*.xlsx"))

    @property
    def bundle(self) -> Path | None:
        """The run bundle (``<results_dir>/<name>.tfopt.zip``), or None if the run wrote none."""
        if self.result is not None:
            return self.result.bundle
        path = self.results_dir / f"{self.results_dir.name}.tfopt.zip"
        return path if self.has_result and path.is_file() else None

    def fit(self, progress=None, quiet=False, **settings) -> "TFOpt":
        """Fit the study: ``api.run(api.load_study(folder, **settings))``. Returns self.

        Args:
            progress, quiet: As ``api.run``.
            **settings: RunConfig settings (``n_starts``, ``method``, ...), over those of the folder's tfopt.toml.
        """
        from tfopt import api
        config = self.config(**settings)
        self.result = api.run(config, progress=progress, quiet=quiet)
        self._results_dir, self._tables, self._bundle_tables = self.result.results_dir, None, None
        return self

    # ------------------------------------------------------------------------------------------------ tables

    def tables(self) -> dict:
        """Every table of ``tfopt.analysis.network_readout`` (``fitanalysis.regulatory.analyze``), by name."""
        if self._tables is None:
            self._require()
            from tfopt.analysis import network_readout
            self._tables = network_readout(self.results_dir)
        return {name: t.copy() for name, t in self._tables.items()}

    def load(self) -> "pd.DataFrame":
        """The regulatory load of each TF (``regulatory_load``), largest first."""
        return self.tables()["regulatory_load"]

    def contributions(self, target=None) -> "pd.DataFrame":
        """The contribution of each TF to each target mRNA (``edge_contributions``), or to one target."""
        table = self.tables()["edge_contributions"]
        if target is None:
            return table
        if target not in set(table["mRNA"]):
            raise KeyError(f"no target {target!r} in the fit; targets: {', '.join(sorted(map(str, set(table['mRNA']))))}")
        return table[table["mRNA"] == target]

    def knockouts(self) -> "pd.DataFrame":
        """The effect of removing each TF from each target, parameters fixed (``knockout_effects``).

        A long table, one row per (mRNA, TF); ``kinopt.KinOpt.knockouts()`` is a grid instead."""
        return self.tables()["knockout_effects"]

    def _require(self):
        if not self.has_result:
            raise FileNotFoundError(f"{self.results_dir} holds no TFOpt result; call .fit() first")

    def _bundle(self) -> tuple:
        """``tfopt.bundle.build.build_tables(results_dir)``: (tables, context)."""
        if self._bundle_tables is None:
            self._require()
            from tfopt.bundle.build import build_tables
            self._bundle_tables = build_tables(self.results_dir)
        return self._bundle_tables

    def _bundle_table(self, name):
        tables, context = self._bundle()
        if name not in tables:
            why = next((m["reason"] for m in context["missing"] if m["item"] == f"table {name}"), "not written")
            raise KeyError(f"table {name} is not available: {why}")
        return tables[name].copy()

    @staticmethod
    def _rows(table, column, value, what):
        if value is None:
            return table
        if value not in set(table[column]):
            raise KeyError(f"no {what} {value!r} in the fit; {what}s: {', '.join(sorted(map(str, set(table[column]))))}")
        return table[table[column] == value]

    def activity(self) -> "pd.DataFrame":
        """The activity of each TF over time (``tf_activity`` of ``bundle.build.build_tables``: tf, time, activity)."""
        return self._bundle_table("tf_activity")

    def dominant(self, target=None) -> "pd.DataFrame":
        """Which TF dominates each target mRNA, overall and early/middle/late (``target_dominant_regulators``)."""
        return self._rows(self.tables()["target_dominant_regulators"], "mRNA", target, "target")

    def effects(self) -> "pd.DataFrame":
        """Per TF: the size and peak of its effect, and whether it is complete (``regulatory_effect_summary``)."""
        return self.tables()["regulatory_effect_summary"]

    def components(self, tf=None) -> "pd.DataFrame":
        """What makes up each TF's signal: its protein (or mRNA) and its sites, with β (``protein_phosphosite_components``)."""
        return self._rows(self.tables()["protein_phosphosite_components"], "TF", tf, "TF")

    def bounds(self) -> "pd.DataFrame":
        """Each β with flags at or outside its bounds (``beta_bound_pressure``)."""
        return self.tables()["beta_bound_pressure"]

    def quality(self) -> "pd.DataFrame":
        """Goodness of fit per target mRNA: MSE, RMSE, MAE and the AUCs (``fit_quality``)."""
        return self.tables()["fit_quality"]

    def warnings(self) -> "pd.DataFrame":
        """The warnings of the readout (``warnings`` of ``network_readout``)."""
        return self.tables()["warnings"]

    def similarity(self) -> "pd.DataFrame":
        """The discrete Fréchet distance of observed and fitted series per target (``analysis.curve_similarity``), on the
        run's time points; its summary in ``.attrs["summary"]``."""
        self._require()
        from tfopt.analysis import curve_similarity, load_run
        run = load_run(self.results_dir)
        return curve_similarity(run.observed, run.estimated, run.time_points)

    def curves(self, target=None) -> "pd.DataFrame":
        """Observed and fitted mRNA per target and time (``analysis.load_run``), long: mRNA, time, observed, fitted."""
        self._require()
        import pandas as pd
        from tfopt.analysis import load_run
        run = load_run(self.results_dir)
        times = [float(t) for t in run.time_points]

        def long(frame, name):
            wide = frame.set_index("mRNA")
            wide.columns = times
            return wide.stack().rename(name)
        table = pd.concat([long(run.observed, "observed"), long(run.estimated, "fitted")], axis=1)
        table = table.rename_axis(["mRNA", "time"]).reset_index()
        return self._rows(table, "mRNA", target, "target").reset_index(drop=True)

    def edges(self, target=None) -> "pd.DataFrame":
        """The TF → target edges of `contributions` with two signs: ``sign``, of the contribution (``network_edges`` of
        ``build_tables``, from ``fitanalysis.networks.build_network``), and ``network_sign``, of the network edge
        (``edge_weights``). Neither is used by the fit."""
        table = self.contributions()
        sign = self._bundle_table("network_edges").set_index(["mrna", "tf"])["sign"]
        network = self._bundle_table("edge_weights").set_index(["mrna", "tf"])["network_sign"]
        keys = list(zip(table["mRNA"], table["TF"]))
        table = table.assign(sign=[sign.get(k) for k in keys], network_sign=[network.get(k) for k in keys])
        return self._rows(table, "mRNA", target, "target")

    def weights(self) -> dict:
        """The fitted α and β: ``{"alpha": Alpha Values, "beta": Beta Values}`` of ``api.read_results``."""
        self._require()
        from tfopt import api
        sheets = api.read_results(self.results_dir).sheets
        return {"alpha": sheets["Alpha Values"], "beta": sheets["Beta Values"]}

    def starts(self) -> "pd.DataFrame":
        """One row per multistart start (``api.read_results(...).multistart``)."""
        self._require()
        from tfopt import api
        return api.read_results(self.results_dir).multistart

    def checks(self) -> dict:
        """The checks of the fit, from ``build_tables``: ``constraint_checks``, ``kkt_conditions`` and
        ``prediction_check`` (those the workbook has)."""
        tables, _ = self._bundle()
        return {n: tables[n].copy() for n in ("constraint_checks", "kkt_conditions", "prediction_check") if n in tables}

    def check(self) -> "pd.DataFrame":
        """Whether the study will run, before fitting: the checks of ``api.validate(self.config())``."""
        from tfopt import api
        return api.validate(self.config()).checks

    def verify(self):
        """``bundle.contract.check_bundle`` of the run bundle: ``ok``, ``errors``, ``warnings``."""
        if self.bundle is None:
            raise FileNotFoundError(f"{self.results_dir} has no run bundle; the run writes it with bundle=True "
                                    "(tfopt bundle <results_dir> writes one afterwards)")
        from tfopt.bundle.contract import check_bundle
        return check_bundle(self.bundle)

    def write_tables(self, folder) -> Path:
        """Every table of `tables` as ``<name>.csv`` in ``folder``, as ``tfopt readout`` writes them. Returns the folder."""
        out = Path(folder)
        tables = self.tables()
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        return out

    def page(self, mode="contribution", path=None, min_alpha=0.0, edge_labels=False) -> Path:
        """The interactive TF → mRNA network, as ``tfopt network`` writes it: ``fitanalysis.networks.build_network`` on
        `contributions` and `knockouts`, then ``render_gravis``. Needs gravis (``pip install "tfopt[viz]"``).

        Args:
            mode (str): ``contribution``, ``alpha`` or ``knockout``.
            path (str | Path | None): The HTML to write; default ``<results_dir>/tfopt_network.html``.
            min_alpha, edge_labels: As ``tfopt network``.
        """
        from tfopt.fitanalysis.networks import build_network, render_gravis
        tables = self.tables()
        graph = build_network(tables["edge_contributions"], tables["knockout_effects"], mode=mode, min_alpha=min_alpha)
        try:
            html = render_gravis(graph, edge_labels=edge_labels)
        except ImportError:
            raise ImportError('the interactive network needs gravis: pip install "tfopt[viz]" (in a clone: pixi run -e viz tfopt network ...)') from None
        out = Path(path) if path is not None else self.results_dir / "tfopt_network.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        return out

    #: Folders of a results folder that hold no figures of the run.
    _NOT_FIGURES = ("inputs", "logs", "readout")

    def figures(self) -> dict:
        """The figure files the run wrote (its plots: multistart, fit analysis, per target ``<target>_model_fit_``),
        keyed by their path in the results folder. Nothing is drawn."""
        self._require()
        root = self.results_dir
        found = {}
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if (p.is_file() and p.suffix in (".png", ".svg", ".pdf", ".html") and rel.parts[0] not in self._NOT_FIGURES
                    and not rel.parts[0].endswith(".tfopt") and p.name not in ("report.html", "tfopt_network.html")):
                found[rel.as_posix()] = p
        if not found:
            raise FileNotFoundError(f"{root} has no figures; the run writes them with plots=True")
        return found

    def report_page(self) -> Path:
        """The run's ``report.html`` (``local.utils.iodata.create_report``)."""
        self._require()
        path = self.results_dir / "report.html"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; the run writes it with report=True")
        return path

    # ----------------------------------------------------------------------------------------------- figures

    def plot_load(self, top=10):
        """A bar chart of ``total_load_auc_abs`` of the ``top`` TFs of `load`. Returns the Figure."""
        from matplotlib.figure import Figure
        table = self.load().head(top).iloc[::-1]
        fig = Figure(figsize=(6, 0.4 * len(table) + 1.2))
        ax = fig.add_subplot()
        ax.barh(table["TF"].astype(str), table["total_load_auc_abs"])
        ax.set_xlabel("regulatory load (AUC of |contribution|)")
        ax.set_title(f"TF load, top {len(table)}")
        fig.tight_layout()
        return fig

    def plot_diagram(self, **options):
        """The model diagram of ``analysis.diagrams.make_tfopt_diagram_dot``, with the β bounds of the fit (else of the
        folder's settings). Needs pydot (``pip install "tfopt[viz]"``) and Graphviz's ``dot`` program; without them,
        that function's error says what to install. Returns the Figure.

        Args:
            **options: Passed to make_tfopt_diagram_dot (``tf_psites``, ``n_tfs``, ``rankdir``, ``dpi``).
        """
        return self._draw("make_tfopt_diagram_dot", options)

    def plot_constraints(self, **options):
        """The constraint diagram of ``analysis.diagrams.make_tfopt_constraints_graph_dot``, drawn as `plot_diagram`.
        Needs pydot and Graphviz, as `plot_diagram`. Returns the Figure."""
        return self._draw("make_tfopt_constraints_graph_dot", options)

    def _draw(self, function, options):
        import tempfile

        import matplotlib.image as mpimg
        from matplotlib.figure import Figure

        from tfopt.analysis import diagrams
        if self.has_result:
            from tfopt.analysis import load_run
            c = load_run(self.results_dir).config
            bounds = c.get("lower_bound", -4.0), c.get("upper_bound", 4.0)
        else:
            c = self.config()
            bounds = c.lower_bound, c.upper_bound
        options = {"lower_bound": bounds[0], "upper_bound": bounds[1], **options}
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "diagram.png"
            getattr(diagrams, function)(str(png), **options)
            image = mpimg.imread(png)
        fig = Figure(figsize=(image.shape[1] / 300, image.shape[0] / 300), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(image)
        ax.set_axis_off()
        return fig
