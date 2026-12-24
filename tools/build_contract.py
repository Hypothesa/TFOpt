#!/usr/bin/env python3
"""Write the TFOpt run-bundle contract (maintainer tool, not shipped in the package as code).

Writes ``manifest.schema.json`` and ``tables.json`` in phoskintime-vis's contract format (as KinOpt's
``tools/build_contract.py``) to both ``tfopt/bundle/contract/<VERSION>/`` (packaged; read by the bundle writer and
``tfopt bundle --check``) and ``contracts/tfopt/<VERSION>/`` (published). A test checks that the two copies are identical
and equal to this file. Also regenerates the table reference in ``docs/Documentation/bundle.md``.

TFOpt's model: target mRNA_i(t) = transform(Σ_TF α_i,TF · (β_TF,0 · X_TF(t) + Σ_s β_TF,s · S_TF,s(t))), with X_TF the
TF's input1 protein row (else its input3 mRNA), S_TF,s its own input1 phosphosites and the TF → mRNA edges from
the network (ptmweave-network/1). Version 1.0 is frozen: bundles written by TFOpt 0.2 and earlier are still checked
against it. 1.1 adds columns, the table entities and manifest sections; it removes and retypes nothing. 1.1 is frozen
too: 1.2 adds the columns ``edge_weights.conditional`` and ``regulator_weights.beta_status`` and the manifest section
``tf_data`` (issue #26, as KinOpt's contract 1.2), and ``edge_weights.baseline_share`` and ``baseline_high`` (the
setting baseline_share), again removing and retyping nothing. The tables follow KinOpt's contract where the concept is the same, with mRNA targets instead of
phosphosites and TFs instead of kinases.

Usage:
    pixi run -e dev python tools/build_contract.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = "1.2"
S, I, F, B = "string", "int64", "float64", "bool"


def c(name, dtype, nullable=False, unit=None, description=""):
    col = {"name": name, "dtype": dtype, "nullable": nullable}
    if unit:
        col["unit"] = unit
    if description:
        col["description"] = description
    return col


MRNA = c("mrna", S, description="target mRNA: UniProt accession of the encoded protein")
TF = c("tf", S, description="transcription factor: UniProt accession")
SITE_ID = c("site_id", S, True, description="canonical id of the row: the TF's accession, or ACC-S-15-phospho for its "
                                            "phosphosite")
TF_GENE = c("tf_gene", S, True, description="gene symbol of the TF, for display only")
SERIES = [MRNA, c("time", F, unit="min", description="RNA time point (time_points)"), c("value", F, True)]
WINDOWS = ("early", "middle", "late")

TABLES = {
    # ----------------------------------------------------------------------------------------- core
    "edge_weights": {"core": True, "description": "Fitted TF weights α: one row per (mRNA, TF) edge used by the "
                     "fit (the workbook's Alpha Values). α ∈ [0, 1] and Σ_TF α = 1 per mRNA.",
                     "columns": [MRNA, TF, c("alpha", F, description="α of the edge"),
                                 c("target_id", S, description="canonical id of the target (= mrna)"),
                                 c("source_id", S, description="canonical id of the TF (= tf)"),
                                 c("target_gene", S, True, description="gene symbol of the target, for display only"),
                                 TF_GENE,
                                 c("network_sign", I, True, description="sign of the network edge: +1 activating, -1 "
                                   "inhibiting, 0 unknown or sources that disagree; not used by the fit; null if the "
                                   "edge table is not available"),
                                 c("conditional", B, True, description="the target lost a TF without data "
                                   "(tf_data_fallback = drop): its α sum to 1 over the TFs that are left, so they can "
                                   "hold the share of the dropped ones (manifest tf_data); null for a run that "
                                   "recorded no tf_data (TFOpt 0.3 and earlier)"),
                                 c("baseline_share", F, True, description="b_i, the target's baseline share "
                                   "(setting baseline_share): prediction = transform(b_i + (1 - b_i) * sum alpha A), "
                                   "with alpha summing to 1 over the TFs; null without the setting"),
                                 c("baseline_high", B, True, description="baseline_share above 0.95: the target's "
                                   "TFs explain almost nothing of it; null without the setting")]},
    "regulator_weights": {"core": True, "description": "Fitted TF-component weights β (the workbook's Beta Values): "
                          "per TF one TF-level row (component null; its series is given by source) and one row per "
                          "own phosphosite. Σ β = 1 per TF.",
                          "columns": [TF, c("component", S, True,
                                            description="phosphosite of the TF; null = the TF-level term"),
                                      c("source", S, True, description="series behind the row: protein, mrna or "
                                        "first_site for the TF-level term, site for a phosphosite; null for "
                                        "workbooks without the Source column"),
                                      c("beta", F), c("lower", F, description="lower bound of β"),
                                      c("upper", F, description="upper bound of β"),
                                      c("source_id", S, description="canonical id of the TF (= tf)"), SITE_ID, TF_GENE,
                                      c("beta_status", S, True, description="how the TF's β were obtained: fitted (two "
                                        "or more series), or fixed_single_series (one series: β = 1 by the "
                                        "constraint, not from the data); null for a run of TFOpt 0.3 or earlier")]},
    "observed": {"core": True, "description": "Observed mRNA series (the workbook's Observed sheet, input3 rows of "
                 "the fitted targets), tidy.", "columns": SERIES},
    "estimated": {"core": True, "description": "Estimated mRNA series of the selected start (prediction with the "
                  "run's prediction_transform; the workbook's Estimated sheet), tidy.", "columns": SERIES},
    "residuals": {"core": True, "description": "Residuals Observed − Estimated (the workbook's Residuals sheet), "
                  "tidy.", "columns": SERIES},
    "multistart": {"core": True, "description": "One row per start of the multistart.",
                   "columns": [c("start", I), c("seed", I), c("objective", F, True),
                               c("success", B, description="the solver converged and the start is feasible"),
                               c("residual", F, True, description="constraint violation of the start "
                                 "(largest |Σα−1|, |Σβ−1| or bound violation)"),
                               c("accepted", B, description="success, residual <= acceptance_tol and the KKT "
                                 "verdict"),
                               c("selected", B, description="the start written to the workbook")]},
    "metrics": {"core": True, "description": "The workbook's Optimization Results sheet: one row per metric "
                "(numeric value or text, e.g. Prediction transform and Method).",
                "columns": [c("metric", S), c("value", F, True), c("text", S, True)]},
    "entities": {"core": True, "description": "Every input row the run used: its label in the user's file, its "
                 "canonical id and its gene symbol. Rows left out are in manifest.identifiers.unresolved.",
                 "columns": [c("table", S, description="input1 or input3"), c("input", S, description="GeneID and Psite as "
                             "given"), c("id", S, description="canonical id (P04637, P04637-S-15-phospho)"),
                             c("gene", S, True, description="gene symbol, for display only")]},
    # ------------------------------------------------------------------------------ fit diagnostics
    "multistart_parameters": {"core": False, "description": "Every start's α and β (long format); index is the "
                              "position in the parameter vector (arrays/multistart_params.npy). Padding α slots "
                              "(mRNAs with fewer TFs than the widest one) are not listed.",
                              "columns": [c("start", I), c("index", I), c("parameter", S, description="alpha or "
                                                                                                     "beta"),
                                          c("mrna", S, True, description="target mRNA of α; null for β"), TF,
                                          c("component", S, True, description="β component; null for α and for "
                                                                              "a TF's TF-level term"),
                                          c("value", F), dict(SITE_ID, description=SITE_ID["description"] + "; null for "
                                                                                                            "α")]},
    "convergence": {"core": False, "description": "Convergence of each start (from the multistart summary).",
                    "columns": [c("start", I), c("rank", I), c("objective", F, True), c("delta_from_best", F, True),
                                c("success", B), c("constr_violation", F, True), c("runtime_s", F, True, "s"),
                                c("param_l2_norm", F, True), c("nit", I, True), c("final_error", F, True),
                                c("feasible", B), c("kkt_passed", B, True), c("kkt_stationarity", F, True),
                                c("kkt_primal_feasibility", F, True), c("kkt_dual_feasibility", F, True),
                                c("kkt_complementary_slackness", F, True)]},
    "constraint_checks": {"core": False, "description": "Constraint check of the selected start: |Σα−1| per "
                          "mRNA, |Σβ−1| per TF, and α or β bound violations (tolerance: the run's "
                          "feasibility_tol).",
                          "columns": [c("check", S, description="alpha_sum, beta_sum, alpha_bound, beta_bound"),
                                      c("label", S), c("residual", F), c("tolerance", F), c("passed", B)]},
    "kkt_conditions": {"core": False, "description": "KKT diagnostics of the selected start: one row per condition "
                       "(stationarity, primal feasibility, dual feasibility, complementary slackness).",
                       "columns": [c("condition", S), c("residual", F), c("tolerance", F), c("passed", B),
                                   c("source", S, True, description="multipliers from the solver or estimated")]},
    "kkt_multipliers": {"core": False, "description": "Lagrange multipliers: equality (one per sum-to-one "
                        "constraint) and active lower/upper bounds.",
                        "columns": [c("kind", S, description="equality, lower or upper"), c("index", I),
                                    c("label", S), c("value", F)]},
    "prediction_check": {"core": False, "description": "Per target mRNA: the smallest summed prediction "
                         "sum_k alpha_ik * activity_k(t) (before the prediction transform; with the default \"clip\" "
                         "Estimated shows its negative values as 0) and the RNA time points where it is negative. An "
                         "mRNA level cannot be negative, so a flagged target should be inspected (the workbook's "
                         "Prediction Check sheet).",
                         "columns": [MRNA, c("min_prediction", F, True), c("negative_points", I),
                                     c("negative", B, description="negative at any time point")]},
    "reconstruction": {"core": False, "description": "Check that Estimated is reproduced from input1/input3, α, β, "
                       "the Beta Source column and the prediction transform.",
                       "columns": [MRNA, c("max_abs_error", F, True), c("tolerance", F), c("reproduced", B)]},
    # ----------------------------------------------------------------- analyses (former app figures)
    "tf_activity": {"core": False, "description": "TF activity a_TF(t) = β_TF,0 · X_TF(t) + Σ_s β_TF,s · S_TF,s(t) "
                    "on the RNA grid; null if a required series is unavailable.",
                    "columns": [TF, c("time", F, unit="min"), c("activity", F, True)]},
    "contributions": {"core": False, "description": "Signed contribution α_i,TF · a_TF(t) of each TF to each mRNA "
                      "(before the prediction transform).",
                      "columns": [MRNA, TF, c("time", F, unit="min"), c("contribution", F, True)]},
    "regulatory_effect_summary": {"core": False, "description": "Per TF: protein (TF-level) and phosphosite parts "
                                  "of the activity, signed and absolute AUC and peak.",
                                  "columns": [TF, c("complete", B), c("n_phosphosites", I),
                                              c("n_missing_signals", I), c("protein_signed_auc", F, True),
                                              c("phosphosite_signed_auc", F, True),
                                              c("effective_signed_auc", F, True),
                                              c("effective_absolute_auc", F, True),
                                              c("effective_peak_abs", F, True)]},
    "protein_phosphosite_components": {"core": False, "description": "Per TF component: β, the series used, signed "
                                       "and absolute AUC of β · series.",
                                       "columns": [TF, c("psite", S, True, description="null = the TF-level term"),
                                                   c("component", S, description="protein or phosphosite"),
                                                   c("beta", F), c("has_signal", B), c("required_missing", B),
                                                   c("source", S, description="where the series comes from"),
                                                   c("signed_auc", F, True), c("absolute_auc", F, True), SITE_ID]},
    "target_dominant_regulators": {"core": False, "description": "Per mRNA: reconstruction error and the dominant "
                                   "TF (largest share of integrated |contribution|) overall and per time window.",
                                   "columns": [MRNA, c("complete", B), c("n_regulators", I),
                                               c("reconstruction_max_error", F, True)]
                                   + [col for w in ("overall",) + WINDOWS
                                      for col in (c(f"dominant_{w}", S, True), c(f"dominant_{w}_share", F, True))]},
    "regulatory_load": {"core": False, "description": "Per TF: number of targets, total, activating and "
                        "suppressing contribution |AUC|, β at bounds and per-window load.",
                        "columns": [TF, c("n_targets", I), c("n_complete_edges", I), c("complete", B),
                                    c("total_load_auc_abs", F, True), c("known_load_auc_abs", F, True),
                                    c("activating_auc", F, True), c("suppressing_auc", F, True),
                                    c("frac_beta_at_bound", F, True)]
                        + [c(f"absolute_auc_{w}", F, True) for w in WINDOWS]},
    "knockout_effects": {"core": False, "description": "In-silico TF removal (fixed parameters, no refitting): one "
                         "TF removed from one mRNA. delta_auc = baseline − knockout, after the prediction transform "
                         "in both.",
                         "columns": [MRNA, TF, c("complete", B), c("renormalize_alpha", B), c("analysis", S),
                                     c("baseline_auc", F, True), c("knockout_auc", F, True),
                                     c("delta_auc", F, True), c("delta_peak", F, True), c("peak_effect", F, True)]},
    "edge_contributions": {"core": False, "description": "Per (mRNA, TF) edge: α and the signed, absolute, "
                           "activating and suppressing AUC of its contribution, overall and per window.",
                           "columns": [MRNA, TF, c("alpha", F), c("complete", B), c("signed_auc", F, True),
                                       c("absolute_auc", F, True), c("activating_auc", F, True),
                                       c("suppressing_auc", F, True)]
                           + [col for w in WINDOWS for col in (c(f"absolute_auc_{w}", F, True),
                                                               c(f"signed_auc_{w}", F, True))]},
    "beta_bound_pressure": {"core": False, "description": "Per β: at or outside the bounds.",
                            "columns": [TF, c("psite", S, True, description="null = the TF-level term"),
                                        c("beta", F), c("at_bound", B), c("outside_bounds", B), SITE_ID]},
    "alpha_summary": {"core": False, "description": "Per mRNA: number of TFs, Σα, zero α and largest α.",
                      "columns": [MRNA, c("n_regulators", I), c("alpha_sum", F), c("n_zero_alpha", I),
                                  c("alpha_max", F, True)]},
    "fit_quality": {"core": False, "description": "Per mRNA: MSE, RMSE, MAE and observed and estimated AUC.",
                    "columns": [MRNA, c("complete_fit_curve", B), c("mse", F, True), c("rmse", F, True),
                                c("mae", F, True), c("observed_auc", F, True), c("estimated_auc", F, True)]},
    "network_edges": {"core": False, "description": "TF → mRNA network edges with α, signed contribution AUC, "
                      "removal effect, sign and drawing weight (the former network views; sign from the signed "
                      "contribution, weight |signed_auc|, else |α|).",
                      "columns": [TF, MRNA, c("alpha", F), c("signed_auc", F, True), c("delta_auc", F, True),
                                  c("sign", F, True), c("weight", F)]},
    "network_nodes": {"core": False, "description": "Network nodes (TFs and mRNAs) with degree.",
                      "columns": [c("node", S), c("kind", S, description="TF or mRNA"), c("label", S),
                                  c("degree", I)]},
    "curve_similarity": {"core": False, "description": "Discrete Fréchet distance between observed and estimated "
                         "series per mRNA (time normalised to [0, 1]).",
                         "columns": [MRNA, c("valid", B), c("has_missing_values", B), c("frechet", F, True),
                                     c("frechet_rank", I, True)]},
}

RESIM = {"tf_series": {"description": "The series of every TF component the model used, on the RNA grid (input1 "
                       "aligned by time, or input3 mRNA, as the Beta Source column says): X_TF(t) and S_TF,s(t).",
                       "columns": [TF, c("component", S, True, description="null = the TF-level term"),
                                   c("source", S, True, description="where the series comes from: input1 "
                                     "protein, input1 phosphosite, input3 mRNA fallback or input1 first phosphosite "
                                     "(legacy_first_site); null if unavailable"),
                                   c("time", F, unit="min"), c("value", F, True), SITE_ID]}}

SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}


def _input(names):
    return {"type": "object", "required": ["name", "sha256", "copied"],
            "properties": {"name": {"type": "string", "enum": names}, "sha256": {"$ref": "#/$defs/sha256"},
                           "bytes": {"type": "integer", "minimum": 0}, "copied": {"type": "boolean"},
                           "path": {"type": "string"}, "description": {"type": "string"}}}


MANIFEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": f"https://github.com/bibymaths/TFOpt/contracts/tfopt/{VERSION}/manifest.schema.json",
    "title": f"TFOpt run bundle manifest, bundle_schema {VERSION}",
    "type": "object",
    "required": ["bundle_schema", "bundle_id", "created_utc", "producer", "workflows", "model", "config",
                 "config_sha256", "parameter_order_sha256", "seeds", "inputs", "source_inputs", "files", "missing",
                 "skipped", "warnings", "network_provenance", "identifiers", "time", "values", "weight_signs"],
    "properties": {
        "bundle_schema": {"type": "string", "const": VERSION},
        "bundle_id": {"type": "string", "pattern": "^tfopt-[0-9a-f]{16}$"},
        "created_utc": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"},
        "run_created_utc": {"type": "string"},
        "producer": {"type": "object", "required": ["tfopt_version", "git_commit"],
                     "properties": {"tfopt_version": {"type": "string"},
                                    "git_commit": {"type": ["string", "null"]},
                                    "git_branch": {"type": ["string", "null"]},
                                    "git_dirty": {"type": ["boolean", "null"]},
                                    "repository": {"type": "string"}, "doi": {"type": ["string", "null"]},
                                    "bundle_writer_version": {"type": "string"}}},
        "workflows": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["local"]}},
        "model": {"type": "object", "required": ["model_id"],
                  "properties": {"model_id": {"type": "string"}, "variant": {"type": "string"},
                                 "description": {"type": "string"}}},
        "config": {"type": "object", "required": ["method", "n_starts", "jitter_scale", "start_seed", "seed",
                                                  "prediction_transform", "tf_protein_source", "ms_alignment",
                                                  "time_points", "ms_time_points", "lower_bound", "upper_bound"]},
        "config_sha256": {"$ref": "#/$defs/sha256"},
        "parameter_order_sha256": {"$ref": "#/$defs/sha256"},
        "seeds": {"type": "object", "required": ["start_seed", "base_seed", "starts"],
                  "properties": {"start_seed": {"type": "integer"}, "base_seed": {"type": "integer"},
                                 "starts": {"type": "array", "items": {"type": "integer"}}}},
        "selected_start": {"type": "integer", "minimum": 0},
        "inputs": {"type": "array", "items": _input(["input1", "input3", "input4"])},
        # The files the user gave. Not in "inputs": a 1.0 reader checks a newer minor against its own names there
        "source_inputs": {"type": "array", "items": _input(["input1", "input3", "data", "ids"])},
        "network_provenance": {
            "type": "object",
            "required": ["format", "ptmweave_version", "input_sha256", "edges_sha256", "edges_file", "files_sha256", "licences", "sources",
                         "edges_used", "edges_left_out", "score_used_as_weight", "storage", "manifest"],
            "properties": {"format": {"type": "string", "const": "ptmweave-network/1"},
                           "ptmweave_version": {"type": ["string", "null"]},
                           "input_sha256": {"$ref": "#/$defs/sha256"}, "edges_sha256": {"$ref": "#/$defs/sha256"},
                           "edges_file": {"type": "string", "enum": ["edges.parquet", "edges.csv"]},
                           "files_sha256": {"type": "object"},
                           "licences": {"type": "object", "required": ["licences", "non_commercial",
                                                                       "no_redistribution"]},
                           "sources": {"type": "object"}, "edges_used": {"type": "integer", "minimum": 0},
                           "edges_left_out": {"type": "object"}, "sign_conflicts": {"type": "integer", "minimum": 0},
                           "score_used_as_weight": {"type": "boolean", "const": False},
                           "unmapped": {"type": "array"},
                           "storage": {"type": "string", "enum": ["copy", "reference"]},
                           "manifest": {"type": ["string", "null"]}}},
        "identifiers": {"type": "object", "required": ["scheme", "unresolved"],
                        "properties": {"scheme": {"type": "string", "const": "ptmweave"},
                                       "unresolved": {"type": "array", "items": {
                                           "type": "object", "required": ["table", "input", "status", "reason"],
                                           "properties": {"table": {"type": "string", "enum": ["input1", "input3"]},
                                                          "input": {"type": "string"},
                                                          "status": {"type": "string", "enum": [
                                                              "unknown", "isoform", "ambiguous_gene",
                                                              "residue_mismatch"]},
                                                          "reason": {"type": "string"}}}}}},
        "time": {"type": "object", "required": ["input_layout", "input1", "input3"],
                 "properties": {"input_layout": {"type": "string", "const": "named_times/1"},
                                "input1": {"$ref": "#/$defs/times"}, "input3": {"$ref": "#/$defs/times"}}},
        "values": {"type": "object", "required": ["fitted_scale", "input1", "input3"],
                   "properties": {"fitted_scale": {"type": "string", "const": "linear_fc"},
                                  "input1": {"$ref": "#/$defs/values"}, "input3": {"$ref": "#/$defs/values"}}},
        # Only for a run of a study folder: what was read from which sheet, and the sha256 of the folder's files
        "study": {"type": "object", "required": ["name", "condition", "layers", "files_sha256"],
                  "properties": {"name": {"type": "string"}, "condition": {"type": "string"},
                                 "conditions": {"type": "array", "items": {"type": "string"}},
                                 "layers": {"type": "object"}, "network_storage": {"type": "string"},
                                 "files_sha256": {"type": "object"}}},
        # TFs without data and what tf_data_fallback did with their edges (tfopt.processing.tfdata; issue #26)
        "tf_data": {"type": "object",
                    "required": ["fallback", "tfs_without_data", "dropped_edges", "conditional_targets",
                                 "targets_without_tf", "targets_dropped", "own_gene_edges"],
                    "properties": {
                        "fallback": {"type": "string", "enum": ["drop", "error", "drop_targets"]},
                        "has_data": {"type": "string"},
                        "tfs_with_data": {"type": "array"}, "tfs_without_data": {"type": "array"},
                        "dropped_edges": {"type": "array", "items": {
                            "type": "object", "required": ["source_id", "target_id"],
                            "properties": {"source_id": {"type": "string"}, "target_id": {"type": "string"}}}},
                        "conditional_targets": {"type": "array", "items": {
                            "type": "object", "required": ["target_id", "lost_tfs", "remaining_tfs"]}},
                        "targets_without_tf": {"type": "array", "items": {"type": "string"}},
                        "targets_dropped": {"type": "array", "items": {"type": "string"}},
                        "conditional_weights": {"type": "string"},
                        "own_gene_edges": {"type": "array", "items": {
                            "type": "object", "required": ["source_id", "target_id", "series"]}}}},
        "weight_signs": {"type": "object", "required": ["alpha", "beta"],
                         "properties": {"alpha": {"type": "string"}, "beta": {"type": "string"}}},
        "files": {"type": "array", "items": {"$ref": "#/$defs/file"}},
        "missing": {"type": "array", "items": {"$ref": "#/$defs/reasoned"}},
        "skipped": {"type": "array", "items": {"$ref": "#/$defs/reasoned"}},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["message"],
                                                "properties": {"code": {"type": "string"},
                                                               "message": {"type": "string"}}}},
    },
    "$defs": {
        "sha256": SHA,
        "times": {"type": "object", "required": ["time_unit", "times", "times_min"],
                  "properties": {"time_unit": {"type": "string", "enum": ["s", "min", "h"]},
                                 "times": {"type": "array", "items": {"type": "number"}},
                                 "times_min": {"type": "array", "items": {"type": "number"}}}},
        "values": {"type": "object", "required": ["value_type", "baseline", "no_reference"],
                   "properties": {"value_type": {"type": "string", "enum": ["linear_fc", "log2_fc", "intensity",
                                                                            "log2_intensity", "mixed"]},
                                  "baseline": {"type": ["number", "null"]},
                                  "no_reference": {"type": "array", "items": {"type": "string"}}}},
        "reasoned": {"type": "object", "required": ["item", "reason"],
                     "properties": {"item": {"type": "string"}, "reason": {"type": "string"}}},
        "column": {"type": "object", "required": ["name", "dtype"],
                   "properties": {"name": {"type": "string"}, "dtype": {"type": "string"},
                                  "nullable": {"type": "boolean"}}},
        "file": {"type": "object", "required": ["path", "sha256", "bytes", "kind"],
                 "properties": {"path": {"type": "string", "pattern": "^(provenance|tables|arrays|resim)/[^/].*$"},
                                "sha256": {"$ref": "#/$defs/sha256"},
                                "bytes": {"type": "integer", "minimum": 0},
                                "kind": {"type": "string", "enum": ["provenance", "table", "array", "resim"]},
                                "table": {"type": "string"}, "rows": {"type": "integer", "minimum": 0},
                                "columns": {"type": "array", "items": {"$ref": "#/$defs/column"}},
                                "array": {"type": "object"}}},
    },
}

TABLES_JSON = {
    "bundle_schema": VERSION,
    "status": "STABLE",
    "producer": "tfopt",
    "tables": TABLES,
    "resim": RESIM,
    "arrays": {"multistart_params": {"description": "Parameter vectors of all starts, shape (start, parameter), "
                                     "ordered by start; parameter order: α per mRNA (Observed order) and TF slot, "
                                     "padded to the widest mRNA, then β per TF (TF-level term, then its sites), as "
                                     "multistart_parameters.index.",
                                     "dtype": "float64", "axes": ["start", "parameter"]}},
    "dtypes": {"string": "UTF-8 string", "int64": "64-bit integer", "float64": "IEEE double", "bool": "boolean"},
    "rules": [
        "Tables are Parquet files under tables/<table>.parquet; resim tables under resim/<name>.parquet.",
        "Arrays are NumPy .npy files under arrays/<name>.npy.",
        "Null means missing; producers must not write 0 or NaN-as-0 for missing values.",
        "Unknown extra columns are allowed within a minor version; removing or retyping a column needs a major "
        "version.",
        "Every file of the bundle is listed in manifest.json with its sha256 and size; unlisted files are errors.",
        "Identifiers are ptmweave's: a protein (and its gene) is a UniProt accession, a site ACC-RES-POS-ptm. Gene symbols "
        "are for display only and are never a join key.",
        "Negative beta values are kept in every start; manifest.weight_signs says what the signs mean.",
        "A network that may not be redistributed is referenced by sha256 (network_provenance.storage reference); neither "
        "its files nor input4 are copied.",
        "provenance/General/multistart_params.npz holds every start's weights as params (rows: starts, columns: the "
        "workbook's Alpha Values rows, then its Beta Values rows) with start_id; multistart_summary.csv beside it has rank.",
        "Core tables are always present; any other table may be absent only if listed in manifest.missing.",
    ],
}


DOCS_PAGE = ROOT / "docs" / "Documentation" / "bundle.md"
BEGIN, END = "<!-- tables:begin (generated by tools/build_contract.py) -->", "<!-- tables:end -->"


def tables_markdown(tables_json: dict) -> str:
    """The per-table reference of the bundle docs page, generated from tables.json."""
    def md(text):
        return text.replace("[", "\\[").replace("|", "\\|")

    def section(name, spec, folder):
        core = " (core)" if spec.get("core") else ""
        lines = [f"### `{folder}/{name}.parquet`{core}", "", md(spec["description"]), "",
                 "| Column | dtype | Nullable | Unit | Description |", "|---|---|---|---|---|"]
        for col in spec["columns"]:
            lines.append(f"| `{col['name']}` | {col['dtype']} | {'yes' if col['nullable'] else 'no'} | "
                         f"{col.get('unit', '')} | {md(col.get('description', ''))} |")
        return "\n".join(lines) + "\n"
    parts = [section(n, s, "tables") for n, s in tables_json["tables"].items()]
    parts += [section(n, s, "resim") for n, s in tables_json["resim"].items()]
    for n, a in tables_json["arrays"].items():
        parts.append(f"### `arrays/{n}.npy`\n\n{md(a['description'])} dtype {a['dtype']}, axes "
                     f"{', '.join(a['axes'])}.\n")
    return "\n".join(parts)


def update_docs(tables_json: dict) -> None:
    """Replace the generated part of docs/Documentation/bundle.md."""
    text = DOCS_PAGE.read_text()
    i, j = text.index(BEGIN) + len(BEGIN), text.index(END)
    DOCS_PAGE.write_text(text[:i] + "\n\n" + tables_markdown(tables_json) + "\n" + text[j:])


def main():
    for folder in (ROOT / "tfopt" / "bundle" / "contract" / VERSION, ROOT / "contracts" / "tfopt" / VERSION):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.schema.json").write_text(json.dumps(MANIFEST_SCHEMA, indent=2, ensure_ascii=False) + "\n")
        (folder / "tables.json").write_text(json.dumps(TABLES_JSON, indent=2, ensure_ascii=False) + "\n")
        print("wrote", folder)
    update_docs(TABLES_JSON)
    print("updated", DOCS_PAGE)


if __name__ == "__main__":
    main()
