"""Differentiable transcription-factor model.

Originally implemented by Philomina Lillie Normann.
This version has been modified and optimized
for consistency & speed in submodules by Abhinav Mishra.

The standalone implementation uses JAX float64 and one prediction transform shared by the objective and the
Estimated sheet (default "clip", the behaviour so far).
"""
import jax
import jax.numpy as jnp

#: Transforms applied to the summed prediction, in the objective and in Estimated alike (issue #10, I2; same names
#: and behaviour as KinOpt 0.11). "clip" (default; the behaviour so far): max(0, x), whose gradient is 0 where x < 0,
#: so a target predicted below zero at every time point does not move. "none": x unchanged (predictions may be
#: negative). "softplus": log(1 + exp(x)), smooth and positive, with a non-zero gradient everywhere.
PREDICTION_TRANSFORMS = ("clip", "none", "softplus")


def apply_prediction_transform(pred, transform="clip"):
    """Apply the prediction transform to the summed prediction (see ``PREDICTION_TRANSFORMS``)."""
    if transform == "clip":
        return jnp.clip(pred, 0., None)
    if transform == "none":
        return pred
    if transform == "softplus":
        return jnp.logaddexp(0., pred)  # log(1 + exp(x)) without overflow
    raise ValueError(f"Unknown prediction_transform {transform!r}; choose from {', '.join(PREDICTION_TRANSFORMS)}")


def compute_predictions(x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                        beta_start_indices, num_psites, prediction_transform="clip"):
    x = jnp.asarray(x, dtype=jnp.float64)
    protein = jnp.asarray(tf_protein_matrix, dtype=jnp.float64)[:, :T_use]
    sites = jnp.asarray(psite_tensor, dtype=jnp.float64)[:, :, :T_use]
    starts = jnp.asarray(beta_start_indices, dtype=jnp.int32) + n_genes * n_reg
    counts = jnp.asarray(num_psites, dtype=jnp.int32)
    effect = x[starts, None] * protein
    # Static padded site dimension; masking protects variable-length beta groups.
    for k in range(sites.shape[1]):
        indices = jnp.minimum(starts + k + 1, x.shape[0]-1)
        effect = effect + jnp.where((k < counts)[:, None], x[indices, None] * sites[:, k, :], 0.)
    regs = jnp.asarray(regulators, dtype=jnp.int32)
    selected = effect[jnp.maximum(regs, 0)]
    alpha = x[:n_genes*n_reg].reshape(n_genes, n_reg)
    prediction = jnp.sum(jnp.where((regs >= 0)[..., None], alpha[..., None] * selected, 0.), axis=1)
    return apply_prediction_transform(prediction, prediction_transform)

#: Version of the losses, recorded with every run. 2: the penalties of losses 5 and 6 are scaled by ``penalty_scale``.
#: Before it (no version recorded) they were not, so the same data on a smaller scale gave other weights.
LOSS_VERSION = 2


def penalty_scale(expression_matrix, T_use=None):
    """Mean over the targets of the variance over time of the observed series.

    The squared error shrinks with the square of the changes in the data; the penalty shrinks with it, so that the
    fitted weights do not depend on how large the changes are. 0 for series that do not change (no penalty)."""
    return jnp.mean(jnp.var(jnp.asarray(expression_matrix, dtype=jnp.float64)[:, :T_use], axis=1))


def objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
               beta_start_indices, num_psites, loss_type, lam1=1e-6, lam2=1e-6, prediction_transform="clip",
               penalties=None):
    """The fitted objective: the loss, the scaled regularisation of losses 5 and 6 and, when given, the optional
    penalties (``tfopt.local.objfn.penalties.Penalties``; None: none, as before)."""
    pred = compute_predictions(x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes, beta_start_indices,
                               num_psites, prediction_transform)
    residual = jnp.asarray(expression_matrix, dtype=jnp.float64)[:, :T_use] - pred
    squared = residual ** 2
    terms = jax.lax.switch(jnp.asarray(loss_type, dtype=jnp.int32),
        (lambda: squared, lambda: jnp.abs(residual),
         lambda: 2*(jnp.sqrt(1+squared)-1), lambda: jnp.log1p(squared),
         lambda: jnp.arctan(squared), lambda: squared, lambda: squared))
    beta = jnp.asarray(x, dtype=jnp.float64)[n_genes*n_reg:]
    regularization = jnp.where(loss_type == 5, lam1*jnp.sum(jnp.abs(beta)) + lam2*jnp.dot(beta,beta),
                              jnp.where(loss_type == 6, lam1*jnp.dot(beta,beta), 0.))
    total = jnp.mean(terms) + penalty_scale(expression_matrix, T_use) * regularization
    if penalties is not None:
        total = total + penalties.total(x, pred)
    return total

def objective_wrapper(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                      beta_start_indices, num_psites, loss_type, prediction_transform="clip", penalties=None):
    return objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                      beta_start_indices, num_psites, loss_type, prediction_transform=prediction_transform,
                      penalties=penalties)
