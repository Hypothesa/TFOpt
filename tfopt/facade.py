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
        self._results_dir, self._tables = self.result.results_dir, None
        return self

    # ------------------------------------------------------------------------------------------------ tables

    def tables(self) -> dict:
        """Every table of ``tfopt.analysis.network_readout`` (``fitanalysis.regulatory.analyze``), by name."""
        if self._tables is None:
            if not self.has_result:
                raise FileNotFoundError(f"{self.results_dir} holds no TFOpt result; call .fit() first")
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
        """The effect of removing each TF from each target, parameters fixed (``knockout_effects``)."""
        return self.tables()["knockout_effects"]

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
        folder's settings). Needs Graphviz; without it, that function's error says so. Returns the Figure.

        Args:
            **options: Passed to make_tfopt_diagram_dot (``tf_psites``, ``n_tfs``, ``rankdir``, ``dpi``).
        """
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
            png = Path(tmp) / "tfopt_diagram.png"
            diagrams.make_tfopt_diagram_dot(str(png), **options)
            image = mpimg.imread(png)
        fig = Figure(figsize=(image.shape[1] / 300, image.shape[0] / 300), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(image)
        ax.set_axis_off()
        return fig
