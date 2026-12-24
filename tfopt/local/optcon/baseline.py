"""The optional baseline share b of each target (setting ``baseline_share``; KinOpt #22's step 3, as KinOpt has it).

``prediction_i(t) = transform(b_i + sum_TF a_i,TF * A_TF(t))`` with ``b_i + sum_TF a_i,TF = 1`` and ``0 <= b_i <= 1``: a
part of the target's mRNA that does not change, like a TF whose activity stays 1. That is how it is fitted: every
target gets one more regulator, a TF-level series of ones without sites, so the objective, the bounds and the
sum-to-one constraints are those of any other fit, and the prediction stays 1 where every series is 1 (the reference
time of a fold change). A free b added to the model would give 1 + b there.

The results report ``alpha_i,TF = a_i,TF / sum_TF' a_i,TF'``, the TFs' shares of the part that is not baseline, which
sum to 1 as without the option, and b on its own (Alpha Values "Baseline Share"). A TF's contribution to the target is
then ``(1 - b_i) * alpha_i,TF * A_TF(t)``.
"""
from __future__ import annotations

import numpy as np

#: Name of the constant series among the TFs of a fit; it never appears in the results.
BASELINE = "(baseline)"
#: Above this baseline share a target's TFs explain almost nothing, and their shares mean little: flagged (KinOpt's).
HIGH_BASELINE = 0.95
#: Below this sum of a target's α nothing is left to divide: its TFs get equal shares.
_NOTHING_LEFT = 1e-13
#: What the baseline share means, for the Metadata sheet and the records.
MEANING = ("b_i: the share of target i's mRNA that does not change (a constant series of ones); prediction = "
           "transform(b_i + (1 - b_i) * sum_TF alpha_i,TF * A_TF(t)), with the reported alpha summing to 1 over the TFs")


def add_baseline(tf_ids, tf_protein, tf_psite_data, tf_psite_labels, reg_map, tf_sources, gene_ids, n_times):
    """Add the constant series as the last TF of every fitted target (in place); return ``tf_ids`` with it."""
    if BASELINE in tf_ids:
        raise ValueError(f"a TF is named {BASELINE!r}")
    tf_protein[BASELINE] = np.ones(n_times)
    tf_psite_data[BASELINE], tf_psite_labels[BASELINE] = [], []
    tf_sources[BASELINE] = "protein"
    for gene in gene_ids:
        reg_map[gene] = [*reg_map[gene], BASELINE]
    return [*tf_ids, BASELINE]


def remove_baseline(tf_ids, reg_map, tf_sources):
    """The TFs, edges and sources without the constant series (copies)."""
    return ([tf for tf in tf_ids if tf != BASELINE],
            {g: [tf for tf in tfs if tf != BASELINE] for g, tfs in reg_map.items()},
            {tf: s for tf, s in tf_sources.items() if tf != BASELINE})


class Split:
    """Turns a fitted parameter vector (with the baseline) into the reported one (without it) and the shares b.

    Args:
        regulators (ndarray): The fit's regulator indices, (n_genes, n_reg), -1 for padding; the baseline is the last
            valid regulator of every target.
        n_reg (int): Regulator slots per target in the fit.
        beta_start_indices, num_psites (ndarray): The fit's β layout per TF (the baseline is the last TF).
    """

    def __init__(self, regulators, n_reg, beta_start_indices, num_psites):
        self.regulators = np.asarray(regulators)
        self.n_genes, self.n_reg = self.regulators.shape[0], int(n_reg)
        self.counts = (self.regulators >= 0).sum(axis=1)            # the baseline included
        self.n_reg_reported = max(1, int(self.counts.max()) - 1)
        self.n_alpha = self.n_genes * self.n_reg
        starts, sites = np.asarray(beta_start_indices, int), np.asarray(num_psites, int)
        self.baseline_beta = self.n_alpha + int(starts[-1])         # its one β (no sites)
        if sites[-1] != 0:
            raise ValueError("the baseline must be the last TF, without sites")
        last = self.regulators[np.arange(self.n_genes), self.counts - 1]
        if (self.counts < 1).any() or (last != len(sites) - 1).any():
            raise ValueError("the baseline must be the last regulator of every target")

    def __call__(self, x):
        """Return ``(reported, shares)``: the vector without the baseline (α rescaled to sum 1 per target over the
        TFs; padding to ``n_reg_reported``), and b per target."""
        x = np.asarray(x, dtype=np.float64)
        alpha = x[:self.n_alpha].reshape(self.n_genes, self.n_reg)
        reported = np.zeros((self.n_genes, self.n_reg_reported))
        shares = np.zeros(self.n_genes)
        for i, count in enumerate(self.counts):
            tfs, b = alpha[i, :count - 1], alpha[i, count - 1]
            total = tfs.sum()
            reported[i, :count - 1] = tfs / total if total > _NOTHING_LEFT else 1.0 / max(count - 1, 1)
            shares[i] = b
        beta = np.delete(x[self.n_alpha:], self.baseline_beta - self.n_alpha)
        return np.r_[reported.ravel(), beta], shares

    def reported_layout(self, num_psites):
        """``(regulators, n_reg, beta_start_indices, num_psites)`` of the reported vector."""
        regs = np.full((self.n_genes, self.n_reg_reported), -1, dtype=np.int32)
        for i, count in enumerate(self.counts):
            regs[i, :count - 1] = self.regulators[i, :count - 1]
        sites = np.asarray(num_psites, int)[:-1]
        starts = np.r_[0, np.cumsum(1 + sites)[:-1]].astype(int) if len(sites) else np.zeros(0, int)
        return regs, self.n_reg_reported, starts, sites


def high_targets(gene_ids, shares, above=HIGH_BASELINE):
    """The targets whose baseline share is above ``above``."""
    return [g for g, b in zip(gene_ids, shares) if b > above]
