from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def save_results_to_excel(
        gene_ids, tf_ids,
        final_alpha, final_beta, psite_labels_arr,
        expression_matrix, predictions,
        objective_value,
        reg_map,
        filename=None,
        tf_sources=None,
        prediction_transform="clip",
        kkt_report=None,
        method=None,
        prediction_check=None,
        time_points=None,
        genes=None,
        metadata=None,
        entities=None,
        conditional=None,
        beta_status=None,
        baseline=None,
        penalties=None,
):
    """
    Save the optimization results to an Excel file.

    Args:
        gene_ids (list): List of gene identifiers.
        tf_ids (list): List of TF identifiers.
        final_alpha (np.ndarray): Final alpha values.
        final_beta (np.ndarray): Final beta values.
        psite_labels_arr (list): List of phosphorylation site labels.
        expression_matrix (np.ndarray): Observed expression levels.
        predictions (np.ndarray): Predicted expression levels.
        objective_value (float): Objective value from optimization.
        reg_map (dict): Mapping of genes to regulators.
        filename (str): Path to the output Excel file.
        tf_sources (dict, optional): TF -> series behind its TF-level beta ("protein" | "mrna" | "first_site"),
            or the label of its first site for a TF that has only sites.
            When given, the Beta sheet gets a "Source" column: that value on the TF-level row, "site" on site rows.
        prediction_check (DataFrame, optional): ``tfopt.local.utils.params.prediction_check``'s table; when given,
            it is the sheet "Prediction Check" and Optimization Results gains "Targets with a negative prediction".
        time_points (list): RNA times in minutes; the time columns of Observed, Estimated and Residuals are named by
            them (default: the configured grid).
        genes (dict, optional): Accession -> gene symbol. When given, the identifiers are canonical ids: Alpha Values
            gains target_id, source_id, target_gene and tf_gene, Beta Values source_id, site_id and tf_gene.
        metadata (dict, optional): Provenance, written as the two-column sheet "Metadata" (key, value).
        entities (DataFrame, optional): The entity table, written as the sheet "Entities".
        conditional (set, optional): Targets that lost a TF without data (``tfopt.processing.tfdata``): Alpha Values
            gains "Conditional", true on their rows.
        beta_status (dict, optional): TF -> ``fitted`` or ``fixed_single_series``: Beta Values gains "Status".
        baseline (dict, optional): Target -> baseline share b (``tfopt.local.optcon.baseline``; the α given sum to 1
            over the TFs): Alpha Values gains "Baseline Share" and "Baseline High" (b above HIGH_BASELINE).
        penalties (dict, optional): Label -> value of the optional penalties at the fit, rows of Optimization Results.
    """
    from tfopt.processing.prepare import entity_id
    from tfopt.processing.timecols import format_time
    if time_points is None:
        from tfopt.local.config import constants
        time_points = constants.TIME_POINTS
    time_cols = [format_time(t) for t in time_points]
    if len(time_cols) != np.shape(expression_matrix)[1]:
        raise ValueError(f"{len(time_cols)} time points for {np.shape(expression_matrix)[1]} columns")
    # --- Alpha Values ---
    alpha_rows = []
    n_genes, n_reg = final_alpha.shape
    for i in range(n_genes):
        gene = gene_ids[i]
        actual_tfs = [tf for tf in reg_map[gene] if tf in tf_ids]
        for j, tf_name in enumerate(actual_tfs):
            alpha_rows.append([gene, tf_name, final_alpha[i, j]])
    df_alpha = pd.DataFrame(alpha_rows, columns=["mRNA", "TF", "Value"])

    # --- Beta Values ---
    from tfopt.processing.tfseries import base_row
    beta_rows = []
    for i, tf in enumerate(tf_ids):
        beta_vec = final_beta[i]
        # TF-level beta (base series X_i); the first site for a TF that has only sites
        psite, *source = ("",) if tf_sources is None else base_row(tf_sources[tf])
        beta_rows.append([tf, psite, beta_vec[0], *source])
        for j in range(1, len(beta_vec)):
            beta_rows.append([tf, psite_labels_arr[i][j - 1], beta_vec[j], *([] if tf_sources is None else ["site"])])
    df_beta = pd.DataFrame(beta_rows, columns=["TF", "PSite", "Value", *([] if tf_sources is None else ["Source"])])

    if genes is not None:
        df_alpha = df_alpha.assign(target_id=df_alpha["mRNA"], source_id=df_alpha["TF"],
                                   target_gene=df_alpha["mRNA"].map(genes), tf_gene=df_alpha["TF"].map(genes))
        df_beta = df_beta.assign(source_id=df_beta["TF"], tf_gene=df_beta["TF"].map(genes),
                                 site_id=[entity_id(tf, s) for tf, s in zip(df_beta["TF"], df_beta["PSite"])])
    if conditional is not None:
        df_alpha["Conditional"] = df_alpha["mRNA"].isin(set(conditional))
    if beta_status is not None:
        df_beta["Status"] = df_beta["TF"].map(beta_status)
    if baseline is not None:
        from tfopt.local.optcon.baseline import HIGH_BASELINE
        df_alpha["Baseline Share"] = df_alpha["mRNA"].map(baseline).astype(float)
        df_alpha["Baseline High"] = df_alpha["Baseline Share"] > HIGH_BASELINE

    # --- Residuals ---
    residuals = expression_matrix - predictions
    df_residuals = pd.DataFrame(residuals, columns=time_cols)
    df_residuals.insert(0, "mRNA", gene_ids)

    # --- Observed ---
    df_observed = pd.DataFrame(expression_matrix, columns=time_cols)
    df_observed.insert(0, "mRNA", gene_ids)

    # --- Estimated ---
    df_estimated = pd.DataFrame(predictions, columns=time_cols)
    df_estimated.insert(0, "mRNA", gene_ids)

    # --- Optimization Results ---
    from tfopt.fitanalysis.metrics import fit_metrics
    metrics = {"Objective Value": float(objective_value), **fit_metrics(expression_matrix, predictions),
               "Prediction transform": prediction_transform,  # I2: transform used in the objective and Estimated
               **({} if method is None else {"Method": method}),  # as KinOpt 0.11's Summary rows
               **({} if baseline is None else {"Baseline share": "fitted (Alpha Values, Baseline Share)"}),
               **({} if penalties is None else dict(penalties)),
               **({} if prediction_check is None else
                  {"Targets with a negative prediction": int(prediction_check["negative"].sum())})}
    df_metrics = pd.DataFrame(metrics.items(), columns=["Metric", "Value"])
    if filename is None:  # the configured workbook (read on use, not at import)
        from tfopt.local.config import constants
        filename = constants.OUT_FILE
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        df_alpha.to_excel(writer, sheet_name="Alpha Values", index=False)
        df_beta.to_excel(writer, sheet_name="Beta Values", index=False)
        df_residuals.to_excel(writer, sheet_name="Residuals", index=False)
        df_observed.to_excel(writer, sheet_name="Observed", index=False)
        df_estimated.to_excel(writer, sheet_name="Estimated", index=False)
        df_metrics.to_excel(writer, sheet_name="Optimization Results", index=False)
        if kkt_report is not None:  # I5 (#13): KKT conditions with verdicts, and the multipliers
            kkt_report.conditions.to_excel(writer, sheet_name="KKT Diagnostics", index=False)
            kkt_report.multipliers.to_excel(writer, sheet_name="KKT Multipliers", index=False)
        if prediction_check is not None:
            prediction_check.to_excel(writer, sheet_name="Prediction Check", index=False)
        if entities is not None:
            entities.to_excel(writer, sheet_name="Entities", index=False)
        if metadata is not None:
            pd.DataFrame(metadata.items(), columns=["key", "value"]).to_excel(writer, sheet_name="Metadata", index=False)


def export_to_ode_data_dir(out_file, ode_data_dir, enabled=False):
    """Copy the results workbook into ode_data_dir only when explicitly enabled, never over an existing file.

    ode_data_dir may hold the input data of a downstream model (e.g. PhosKinTime's data/tfopt_results.xlsx), so the
    copy is opt-in (``copy_to_ode_data_dir``) and an existing file there is left untouched. Returns the new path, or
    None when nothing was copied.
    """
    import logging
    import shutil
    log = logging.getLogger("tfopt.export")
    if not enabled:
        log.info("Results workbook not copied to %s (copy_to_ode_data_dir = false)", ode_data_dir)
        return None
    target = Path(ode_data_dir) / Path(out_file).name
    if target.exists():
        log.warning("Not copying the results workbook: %s exists and is never overwritten", target)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_file, target)
    log.info("Results workbook copied to %s", target)
    return target


def export_multistart_results(results):
    """
    Export multiple multistart optimization results to an Excel file.

    Args:
        results (list): List of optimization results, each containing attributes like 'start_id', 'fun', 'success', etc.
            ``rank`` is the position in this list (accepted starts first, then by objective): rank 1 is selected.

    Returns:
        None
    """
    rows = []
    for r in results:
        rows.append({
            "start_id": getattr(r, "start_id", None),
            "fun": float(getattr(r, "fun", np.nan)),
            "success": bool(getattr(r, "success", False)),
            "constraint_violation": float(
                getattr(r, "constr_violation", np.nan)
            ) if hasattr(r, "constr_violation") else np.nan,
            "nit": getattr(r, "nit", None),
            "runtime_s": getattr(r, "runtime_s", np.nan),
            "final_error": getattr(r, "final_error", np.nan),
            "feasible": getattr(r, "feasible", False),
            "accepted": getattr(r, "accepted", False),
            **{k: getattr(r, k, np.nan) for k in ("kkt_passed", "kkt_stationarity", "kkt_primal_feasibility",
                                                   "kkt_dual_feasibility", "kkt_complementary_slackness")},
            "seed": getattr(r, "seed", None),
            "rank": len(rows) + 1,
        })
    return pd.DataFrame(rows)

def workbook_order(reg_counts, n_reg, n_params):
    """Positions of the parameter vector in workbook order: the Alpha Values rows, then the Beta Values rows (the
    padding slots of mRNAs with fewer than ``n_reg`` TFs are left out)."""
    n_alpha = len(reg_counts) * n_reg
    return np.r_[[i * n_reg + j for i, n in enumerate(reg_counts) for j in range(n)],
                 np.arange(n_alpha, n_params)].astype(int)


def save_multistart_solutions_npz(all_results, out_path, order=None, baseline_share=None):
    """
    Saves multistart optimization solutions to a compressed .npz file format.

    This function aggregates optimization results into a structured format and
    saves them in a compressed NumPy .npz file. It processes the solutions,
    extracting relevant attributes such as optimization variables, function values,
    success status, and starting IDs, before saving them for later use.

    Args:
        all_results: list
            A list of optimization result objects. Each result object must have
            the attributes `x` (optimization solution vector) and `fun`
            (objective function value). Optionally, it can have `success`
            (indicating whether the optimization succeeded, defaults to False if
            not present) and `start_id` (identifier of the starting point,
            defaults to -1 if not present).
        out_path: str or Path
            The file path where the compressed .npz file will be saved. The path
            will be converted into a pathlib Path object if it is not already one.
        order: array of int, optional
            ``workbook_order``'s positions. When given, the file also holds ``params``: every start's α and β in the
            order of the workbook's rows (the layout PhosKinTime reads from a KinOpt run folder).
        baseline_share: array (start, target), optional
            Every start's baseline shares (setting ``baseline_share``); stored as ``baseline_share``.
    """
    out_path = Path(out_path)

    X = np.vstack([np.asarray(r.x, dtype=float) for r in all_results])
    fun = np.asarray([float(r.fun) for r in all_results], dtype=float)
    success = np.asarray(
        [bool(getattr(r, "success", False)) for r in all_results],
        dtype=bool,
    )
    start_id = np.asarray(
        [int(getattr(r, "start_id", -1)) for r in all_results],
        dtype=int,
    )

    np.savez_compressed(
        out_path,
        X=X,
        fun=fun,
        success=success,
        start_id=start_id,
        **({} if order is None else {"params": X[:, order]}),
        **({} if baseline_share is None else {"baseline_share": np.asarray(baseline_share, dtype=float)}),
    )