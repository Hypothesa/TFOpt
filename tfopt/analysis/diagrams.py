"""Model diagrams of TFOpt's contribution and constraint structure (``tfopt diagram``).

Adapted from the two TF-specific functions in KinOpt's former scripts/make_kinopt_diagram.py
(bibymaths/KinOpt, 78fb06edc2040b8a1716d3917962279c30c7b9c6); formerly TFOpt's scripts/make_tfopt_diagram.py.
Rendering needs pydot (``pip install "tfopt[viz]"``) and Graphviz's ``dot`` program (a system package; in a clone,
``pixi run -e viz``); with ``outfile=None`` the DOT text is returned
without a renderer.
"""
from pathlib import Path
import shutil
import subprocess
import numpy as np


def _parameters(tf_psites, n_tfs, lower, upper):
    if lower is None or upper is None:
        raise ValueError('Pass the beta bounds (lower_bound, upper_bound) from the configuration')
    counts = [int(tf_psites)]*n_tfs if isinstance(tf_psites, int) else list(tf_psites)
    if n_tfs < 1 or len(counts) != n_tfs or any(int(n)!=n or n<0 for n in counts):
        raise ValueError('Provide a nonnegative phosphosite count for each TF')
    if not np.isfinite([lower,upper]).all() or lower>upper:
        raise ValueError('Configured beta bounds must be finite and ordered')
    return counts, lower, upper


def _render_dot(dot_str, outfile, *, fmt='png', engine='dot'):
    if fmt not in ('png','svg','pdf'):
        raise ValueError('Diagram format must be png, svg or pdf')
    executable = shutil.which(engine)
    if executable is None:
        raise RuntimeError(f'Graphviz renderer missing: the `{engine}` program of Graphviz is not on the PATH. Install '
                           'Graphviz with your package manager (apt install graphviz, brew install graphviz, conda '
                           'install -c conda-forge graphviz); it is not a pip package. In a clone: pixi run -e viz '
                           'tfopt diagram')
    try:
        import pydot
    except ImportError as exc:
        raise RuntimeError('pydot is missing: pip install "tfopt[viz]" (in a clone: pixi run -e viz)') from exc
    graphs = pydot.graph_from_dot_data(dot_str)
    if not graphs:
        raise ValueError('Unable to parse TFOpt DOT diagram')
    path = Path(outfile)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([executable, '-T'+fmt, '-o', str(path)], input=dot_str, text=True, check=True, capture_output=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError('Graphviz did not produce a nonempty diagram')


def make_tfopt_diagram_dot(
        outfile: str | None = "tfopt_diagram.png",
        *,
        fmt: str | None = None,
        engine: str = "dot",
        dpi: int = 300,
        rankdir: str = "TB",
        tf_psites: int | list[int] = 1,
    n_tfs: int = 2,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
):
    """Adapt the pinned reference make_tfopt_diagram_dot to current TFOpt semantics.

    Pass outfile=None to obtain DOT without requiring a renderer.
    """
    import os
    counts, lower_bound, upper_bound = _parameters(tf_psites, n_tfs, lower_bound, upper_bound)

    if fmt is None:
        _, ext = os.path.splitext(outfile or "diagram.png")
        fmt = ext.lstrip(".").lower() or "png"

    # Palette
    col_P = "#ffd1d1"
    col_TF = "#94b9ff"
    col_inp = "#d7e8ff"
    col_alpha = "#7cb518"
    col_beta = "#94b9ff"

    TFs = [f"TF{j}" for j in range(1, n_tfs + 1)]

    dot = []
    dot.append("digraph TFOPT {")
    dot.append(
        f'  graph [rankdir={rankdir}, dpi={dpi}, splines=true, bgcolor="white", nodesep=0.55, ranksep=0.85];'
    )
    dot.append(
        '  node  [shape=circle, style=filled, fontname="Helvetica", fontsize=16, fontcolor="black", penwidth=2];')
    dot.append('  edge  [fontname="Helvetica", fontsize=14, fontcolor="black", penwidth=2, arrowsize=0.9];')

    dot.append(f'  P [label=<mRNA<sub>i</sub><br/>max(0, sum contributions)>, fillcolor="{col_P}", shape=ellipse, width=3.2, fixedsize=false];')

    dot.append('  subgraph cluster_tfopt {')
    dot.append('    label=""; color="white"; penwidth=0;')

    for j, tf in enumerate(TFs, start=1):
        dot.append(f'    {tf} [label=<TF effect<sub>{j}</sub>>, fillcolor="{col_TF}", shape=ellipse, width=1.8, fixedsize=false];')

        tf0 = f"{tf}_0"
        dot.append(f'    {tf0} [label=<TF<sub>{j}</sub>(t)>, fillcolor="{col_inp}", width=1.35, fixedsize=true];')
        dot.append(f'    {tf0} -> {tf} [color="{col_beta}", label=<&#946;<sub>0,{j}</sub>>];')

        for p in range(1, counts[j-1] + 1):
            ps = f"{tf}_p{p}"
            dot.append(
                f'    {ps} [label=<PSite<sub>{p},{j}</sub>(t)>, fillcolor="{col_inp}", width=1.55, fixedsize=true];'
            )
            dot.append(f'    {ps} -> {tf} [color="{col_beta}", label=<&#946;<sub>{p},{j}</sub>>];')

        dot.append(f'    {tf} -> P [color="{col_alpha}", label=<&#945;<sub>i,{j}</sub>>];')

    dot.append('  }')
    dot.append(f'  graph [labelloc=b, fontsize=12, label="Alpha: valid regulators only; padded slots fixed to zero.\\nPer-target alpha sum = 1; per-TF beta sum = 1.\\nConfigured beta bounds: [{lower_bound:g}, {upper_bound:g}].\\nNo phosphosites: protein beta = 1.\\nMissing required signals: reconstruction unavailable."];')
    dot.append(f'  graph [tooltip="Configured beta bounds: [{lower_bound:g}, {upper_bound:g}]; negative coefficients permitted only within these bounds."];')
    dot.append("}")
    dot_str = "\n".join(dot)

    if outfile is not None:
        _render_dot(dot_str, outfile, fmt=fmt, engine=engine)
    return dot_str


def make_tfopt_constraints_graph_dot(
        outfile: str | None = "tfopt_constraints.png",
        *,
        fmt: str | None = None,
        engine: str = "dot",
        dpi: int = 300,
        rankdir: str = "TB",
        tf_psites: int | list[int] = 2,
        n_tfs: int = 2,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
):
    """Adapt the pinned reference make_tfopt_constraints_graph_dot to current TFOpt semantics.

    Pass outfile=None to obtain DOT without requiring a renderer.
    """
    import os
    counts, lower_bound, upper_bound = _parameters(tf_psites, n_tfs, lower_bound, upper_bound)

    if fmt is None:
        _, ext = os.path.splitext(outfile or "diagram.png")
        fmt = ext.lstrip(".").lower() or "png"

    col_P = "#ffd1d1"
    col_TF = "#94b9ff"
    col_inp = "#d7e8ff"
    col_alpha = "#7cb518"
    col_beta = "#94b9ff"
    col_note = "#f2f2f2"

    TFs = [f"TF{j}" for j in range(1, n_tfs + 1)]

    dot = []
    dot.append("digraph TFOPT_CONSTRAINTS {")
    dot.append(f'  graph [rankdir={rankdir}, dpi={dpi}, splines=true, bgcolor="white", nodesep=0.55, ranksep=0.9];')
    dot.append(
        '  node  [shape=circle, style=filled, fontname="Helvetica", fontsize=16, fontcolor="black", penwidth=2];')
    dot.append('  edge  [fontname="Helvetica", fontsize=12, fontcolor="black", penwidth=2, arrowsize=0.9];')

    dot.append(f'  P [label=<mRNA<sub>i</sub><br/>max(0, sum contributions)>, fillcolor="{col_P}", shape=ellipse, width=3.2, fixedsize=false];')

    dot.append(
        '  C [shape=box, style="rounded,filled", '
        f'fillcolor="{col_note}", fontsize=12, label=<'
        '<b>Constraints</b><br/>'
        '&#945;: 0&#8804;&#945;&#8804;1 and &#8721;<sub>j</sub>&#945;<sub>i,j</sub>=1 (valid TF&#8594;mRNA)<br/>'
        f'&#946;: {lower_bound:g}&#8804;&#946;&#8804;{upper_bound:g} (configured)<br/>'
        '&#8721;<sub>p</sub>&#946;<sub>p,j</sub>=1 (per TF mixture; p=0..K)'
        '>];'
    )
    dot.append('  { rank=source; C; }')

    # Alpha normalization box (TF-level)
    dot.append(
        f'  NA_TF [shape=box, style="rounded,filled", fillcolor="{col_note}", fontsize=12, '
        f'label=<&#8721;<sub>j=1..{n_tfs}</sub> &#945;<sub>i,j</sub> = 1<br/>'
        f'<font point-size="10">&#945;<sub>i,j</sub> &#8712; [0,1]</font>>];'
    )

    for j, tf in enumerate(TFs, start=1):
        dot.append(f'  {tf} [label=<TF effect<sub>{j}</sub>>, fillcolor="{col_TF}", shape=ellipse, width=1.8, fixedsize=false];')

        # Connect alpha-normalization node to each TF (dashed)
        dot.append(f'  NA_TF -> {tf} [style=dashed, color="gray50", arrowhead=none];')

        # α edge TF -> P
        dot.append(
            f'  {tf} -> P [color="{col_alpha}", '
            f'label=<&#945;<sub>i,{j}</sub><br/><font point-size="10">[0,1]</font>>];'
        )

        # β-mixture normalization per TF
        bsum = f"NB_{tf}"
        dot.append(
            f'  {bsum} [shape=box, style="rounded,filled", fillcolor="{col_note}", fontsize=12, '
            f'label=<&#8721;<sub>p=0..{counts[j-1]}</sub> &#946;<sub>p,{j}</sub> = 1<br/>'
            f'<font point-size="10">&#946;<sub>p,{j}</sub> &#8712; [{lower_bound:g},{upper_bound:g}]</font>>];'
        )
        dot.append(f'  {bsum} -> {tf} [style=dashed, color="gray50", arrowhead=none];')

        # Inputs feeding TF
        tf0 = f"{tf}_0"
        dot.append(f'  {tf0} [label=<TF<sub>{j}</sub>(t)>, fillcolor="{col_inp}", width=1.25, fixedsize=true];')
        dot.append(
            f'  {tf0} -> {tf} [color="{col_beta}", '
            f'label=<&#946;<sub>0,{j}</sub><br/><font point-size="10">[{lower_bound:g},{upper_bound:g}]</font>>];'
        )

        for p in range(1, counts[j-1] + 1):
            ps = f"{tf}_p{p}"
            dot.append(
                f'  {ps} [label=<PSite<sub>{p},{j}</sub>(t)>, fillcolor="{col_inp}", width=1.45, fixedsize=true];')
            dot.append(
                f'  {ps} -> {tf} [color="{col_beta}", '
                f'label=<&#946;<sub>{p},{j}</sub><br/><font point-size="10">[{lower_bound:g},{upper_bound:g}]</font>>];'
            )

    dot.append(f'  graph [labelloc=b, fontsize=12, label="Alpha: valid regulators only; padded slots fixed to zero.\\nPer-target alpha sum = 1; per-TF beta sum = 1.\\nConfigured beta bounds: [{lower_bound:g}, {upper_bound:g}].\\nNo phosphosites: protein beta = 1.\\nMissing required signals: reconstruction unavailable."];')
    dot.append(f'  graph [tooltip="Configured beta bounds: [{lower_bound:g}, {upper_bound:g}]; negative coefficients permitted only within these bounds."];')
    dot.append("}")
    dot_str = "\n".join(dot)
    if outfile is not None:
        _render_dot(dot_str, outfile, fmt=fmt, engine=engine)
    return dot_str
