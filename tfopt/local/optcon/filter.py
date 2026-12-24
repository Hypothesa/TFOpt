from tfopt.local.optcon.construct import build_fixed_arrays
from tfopt.local.utils.iodata import load_regulation, load_expression_data, load_tf_protein_data


def load_and_filter_data(*, input1=None, input3=None, input4=None, source=None, ms_time_points=None,
                         rna_time_points=None, alignment=None, with_sources=False, tf_data_fallback='drop',
                         with_tf_data=False):
    """
    Load and filter data for the optimization problem.

    Keyword arguments override the configured inputs and series settings (processing/tfseries.py). TFs without a
    base series are dropped with their edges, and every mRNA fallback and dropped edge is logged (T6).
    With ``with_sources`` a tenth element is returned: TF -> "protein" | "mrna" | "first_site", or the
    label of its first site for a TF that has only sites (that site is then its series in ``tf_protein``).
    ``tf_data_fallback`` says what happens to a TF without any series (``tfopt.processing.tfdata``: ``drop``, the
    default, ``error`` or ``drop_targets``); with ``with_tf_data`` the record of it is returned last.

    Returns:
        - gene_ids (list): List of gene IDs.
        - expr_matrix (np.ndarray): Gene expression matrix.
        - expr_time_cols (list): Time columns for expression data.
        - tf_ids (list): List of transcription factor IDs.
        - tf_protein (dict): Dictionary mapping TF IDs to their protein data.
        - tf_psite_data (dict): Dictionary mapping TF IDs to their phosphorylation site data.
        - tf_psite_labels (dict): Dictionary mapping TF IDs to their phosphorylation site labels.
        - tf_time_cols (list): Time columns for TF data.
        - reg_map (dict): Regulation map, mapping gene IDs to their regulators.
    """
    from tfopt.processing.tfseries import log_tf_sources
    gene_ids, expr_matrix, expr_time_cols = load_expression_data(*([] if input3 is None else [input3]))
    series = load_tf_protein_data(*([] if input1 is None else [input1]), expression_file=input3, source=source,
                                  ms_time_points=ms_time_points, rna_time_points=rna_time_points,
                                  alignment=alignment, return_series=True)
    tf_ids, tf_protein, tf_psite_data, tf_psite_labels = series.tf_ids, series.protein, series.sites, series.labels
    tf_time_cols = list(expr_time_cols)
    reg_map = load_regulation(*([] if input4 is None else [input4]))
    targets = set(gene_ids)
    log_tf_sources(series, {gene: tfs for gene, tfs in reg_map.items() if gene in targets})
    from tfopt.processing.tfdata import error_message, tf_data_record
    tf_data = tf_data_record(reg_map, series.sources, series.excluded, targets, tf_data_fallback)
    if tf_data_fallback == 'error' and tf_data['tfs_without_data']:
        raise ValueError(error_message(tf_data))
    import logging
    for gene in tf_data['targets_dropped']:
        logging.getLogger('tfopt.series').warning(
            'Target %s excluded (tf_data_fallback = drop_targets): it lost TF(s) without data', gene)
        reg_map[gene] = []

    # Filter genes: only keep those with at least one regulator.
    filtered_indices = [i for i, gene in enumerate(gene_ids) if any(tf in tf_ids for tf in reg_map.get(gene, []))]
    # Targets with edges but no regulator that has a series are dropped, and logged (I4).
    import logging
    kept = {gene_ids[i] for i in filtered_indices}
    for gene in gene_ids:
        if gene not in kept and reg_map.get(gene):
            logging.getLogger('tfopt.series').warning(
                'Target %s excluded: no regulator with a series (TFs %s)', gene, ', '.join(reg_map[gene]))
    if len(filtered_indices) == 0:
        raise ValueError("No genes with regulators found. Exiting.")
    gene_ids = [gene_ids[i] for i in filtered_indices]
    expr_matrix = expr_matrix[filtered_indices, :]

    # For each gene, filter regulators to those present in tf_ids.
    relevant_tfs = set()
    for gene in gene_ids:
        regs = [tf for tf in reg_map.get(gene, []) if tf in tf_ids]
        reg_map[gene] = regs
        relevant_tfs.update(regs)

    # Filter TFs.
    tf_ids_filtered = [tf for tf in tf_ids if tf in relevant_tfs]
    tf_ids = tf_ids_filtered
    tf_protein = {tf: tf_protein[tf] for tf in tf_ids}
    tf_psite_data = {tf: tf_psite_data[tf] for tf in tf_ids}
    tf_psite_labels = {tf: tf_psite_labels[tf] for tf in tf_ids}

    result = (gene_ids, expr_matrix, expr_time_cols, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols,
              reg_map)
    if with_sources:
        result = (*result, {tf: series.sources[tf] for tf in tf_ids})
    if with_tf_data:
        result = (*result, tf_data)
    return result


def prepare_data(gene_ids, expr_matrix, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols, reg_map):
    """
    Prepares the data for optimization by filtering the expression matrix
    to match the number of time points and building fixed arrays.

    Args:
        gene_ids (list): List of gene IDs.
        expr_matrix (np.ndarray): Gene expression matrix.
        tf_ids (list): List of transcription factor IDs.
        tf_protein (dict): Dictionary mapping TF IDs to their protein data.
        tf_psite_data (dict): Dictionary mapping TF IDs to their phosphorylation site data.
        tf_psite_labels (dict): Dictionary mapping TF IDs to their phosphorylation site labels.
        tf_time_cols (list): Time columns for TF data.
        reg_map (dict): Regulation map, mapping gene IDs to their regulators.
    Returns:
        fixed_arrays (tuple): Tuple containing the fixed arrays:
            - expression_matrix: array of shape (n_genes, T)
            - regulators: array of shape (n_genes, n_reg) with indices into tf_ids.
            - tf_protein_matrix: array of shape (n_TF, T)
            - psite_tensor: array of shape (n_TF, n_psite_max, T), padded with zeros.
            - n_reg: maximum number of regulators per gene.
            - n_psite_max: maximum number of PSites among TFs.
            - psite_labels_arr: list (length n_TF) of lists of PSite names (padded with empty strings).
            - num_psites: array of length n_TF with the actual number of PSites for each TF.
        T_use (int): Number of time points used in the expression matrix.
    """
    T_use = min(expr_matrix.shape[1], len(tf_time_cols))
    expr_matrix = expr_matrix[:, :T_use]
    fixed_arrays = build_fixed_arrays(gene_ids, expr_matrix, tf_ids, tf_protein, tf_psite_data, tf_psite_labels,
                                      reg_map)
    return fixed_arrays, T_use
