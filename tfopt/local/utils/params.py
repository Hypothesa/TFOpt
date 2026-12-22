import numpy as np
from tfopt.local.optcon.construct import build_linear_constraints, constraint_alpha_func, constraint_beta_func
from tfopt.local.config.logconf import LazyLogger

logger = LazyLogger()


def get_optimization_parameters(expression_matrix, tf_protein_matrix, n_reg, T_use,
                                psite_labels_arr, num_psites, lb, ub, *, regulators=None, seed=0):
    """
    Prepare the optimization parameters for the optimization problem.

    Args:
        expression_matrix (np.ndarray): Gene expression matrix.
        tf_protein_matrix (np.ndarray): TF protein matrix.
        n_reg (int): Number of regulators.
        T_use (int): Number of time points to use.
        psite_labels_arr (list): List of phosphorylation site labels for each TF.
        num_psites (np.ndarray): Array containing the number of phosphorylation sites for each TF.
        lb (float): Lower bound for beta parameters.
        ub (float): Upper bound for beta parameters.
    Returns:
        x0 (np.ndarray): Initial guess for the optimization variables.
        n_alpha (int): Number of alpha parameters.
        beta_start_indices (np.ndarray): Starting indices for beta parameters.
        bounds (list): List of bounds for the optimization variables.
        no_psite_tf (np.ndarray): Array indicating whether each TF has no phosphorylation sites.
        n_genes (int): Number of genes.
        n_TF (int): Number of transcription factors.

    """
    from tfopt.local.optcon.feasibility import ParameterGeometry
    n_genes, n_TF = expression_matrix.shape[0], tf_protein_matrix.shape[0]
    num_psites = np.asarray(num_psites, dtype=np.int32)
    no_psite_tf = np.array([(num_psites[i] == 0) or all(label == "" for label in psite_labels_arr[i]) for i in range(n_TF)])
    beta_start_indices = np.r_[0, np.cumsum(1+num_psites)[:-1]].astype(np.int32)
    n_alpha = n_genes*n_reg
    bounds = [(0.,1.)]*n_alpha + [(lb,ub)]*int(np.sum(1+num_psites))
    regs = np.zeros((n_genes,n_reg),dtype=int) if regulators is None else np.asarray(regulators)
    lin_cons = build_linear_constraints(n_genes,n_TF,n_reg,n_alpha,beta_start_indices,num_psites,no_psite_tf,regs)
    geometry = ParameterGeometry(bounds,regs,beta_start_indices,num_psites,n_genes,n_reg,lin_cons)
    x0 = np.asarray(geometry.decode(np.random.default_rng(seed).uniform(.25,.75,geometry.dimension)))
    return x0,n_alpha,beta_start_indices,bounds,no_psite_tf,n_genes,n_TF,num_psites,lin_cons,T_use


def postprocess_results(result, n_alpha, n_genes, n_reg, beta_start_indices, num_psites, reg_map, gene_ids, tf_ids,
                        psite_labels_arr, tf_sources=None):
    """
    Post-process the optimization results to extract the final alpha and beta parameters.

    Args:
        result (OptimizeResult): The result of the optimization.
        n_alpha (int): Number of alpha parameters.
        n_genes (int): Number of genes.
        n_reg (int): Number of regulators.
        beta_start_indices (np.ndarray): Starting indices for beta parameters.
        num_psites (np.ndarray): Array containing the number of phosphorylation sites for each TF.
        reg_map (dict): Regulation map, mapping gene IDs to their regulators.
        gene_ids (list): List of gene IDs.
        tf_ids (list): List of transcription factor IDs.
        psite_labels_arr (list): List of lists containing phosphorylation site labels.
        tf_sources (dict | None): The series behind each TF's first beta, for the log.

    Returns:
        final_x (np.ndarray): Final optimization result.
        final_alpha (np.ndarray): Final alpha parameters reshaped into a matrix.
        final_beta (np.ndarray): Final beta parameters reshaped into a matrix.
    """
    from tfopt.processing.tfseries import base_row
    final_x = result.x
    final_alpha = final_x[:n_alpha].reshape((n_genes, n_reg))
    final_beta = []
    for i in range(len(tf_ids)):
        start = beta_start_indices[i]
        length = 1 + num_psites[i]
        final_beta.append(final_x[n_alpha + start: n_alpha + start + length])
    final_beta = np.array(final_beta, dtype=object)

    alpha_mapping = {}
    for i, gene in enumerate(gene_ids):
        actual_tfs = [tf for tf in reg_map[gene] if tf in tf_ids]
        alpha_mapping[gene] = {}
        for j, tf in enumerate(actual_tfs):
            alpha_mapping[gene][tf] = final_alpha[i, j]

    logger.info("Mapping of TFs to mRNAs (α values):")
    for gene, mapping in alpha_mapping.items():
        logger.info(f"mRNA {gene}:")
        for tf, a_val in mapping.items():
            logger.info(f"TF   {tf}: {a_val:.4f}")

    logger.info("Mapping of TFs to β parameters:")
    for idx, tf in enumerate(tf_ids):
        beta_vec = final_beta[idx]
        logger.info(f"{tf}:")
        base = '' if tf_sources is None else base_row(tf_sources[tf])[0]
        logger.info(f"   {base or f'TF {tf}'}: {beta_vec[0]:.4f}")
        for q in range(1, len(beta_vec)):
            label = psite_labels_arr[idx][q - 1]
            if label == "":
                label = f"PSite{q}"
            logger.info(f"   {label}: {beta_vec[q]:.4f}")

    return final_x, final_alpha, final_beta


def prediction_check(targets, raw, logger=None):
    """Flag the targets whose summed prediction is negative at any RNA time point (KinOpt 0.11.0's check, TF form).

    ``raw`` is the summed prediction ``sum_k alpha_ik * activity_k(t)`` before the prediction transform. With the
    default transform ``"clip"`` its negative values are 0 in Estimated; with ``"none"`` it is the fitted prediction
    itself. An mRNA level cannot be negative, so a flagged target should be inspected.

    Args:
        targets (list of str): The target mRNA (GeneID) of each row of ``raw``.
        raw (array): Summed prediction, shape (n_targets, n_time).
        logger (logging.Logger | None): If given, a warning names the flagged targets.

    Returns:
        pandas.DataFrame: One row per target: ``mRNA``, ``min_prediction``, ``negative_points`` (time points with a
        negative prediction) and ``negative`` (bool).
    """
    import pandas as pd
    raw = np.asarray(raw, dtype=float)
    neg = raw < 0
    table = pd.DataFrame({"mRNA": list(targets),
                          "min_prediction": raw.min(axis=1) if raw.size else np.zeros(len(targets)),
                          "negative_points": neg.sum(axis=1).astype(int), "negative": neg.any(axis=1)})
    flagged = table[table["negative"]]
    if logger is not None and len(flagged):
        logger.warning(f"Summed prediction is negative at {int(flagged['negative_points'].sum())} time points of "
                       f"{len(flagged)} targets: {', '.join(map(str, flagged['mRNA']))} "
                       "(see the workbook sheet 'Prediction Check')")
    return table
