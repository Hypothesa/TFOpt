"""TFOpt run bundles: one self-contained folder (or zip) per run, with its tables, inputs and provenance.

``make_bundle(results_dir)`` writes ``<run>.tfopt/`` (and optionally ``<run>.tfopt.zip``) from a results folder;
``check_bundle(path)`` validates a bundle against the contract (``contracts/tfopt/1.2``; 1.0 and 1.1 bundles are still read) and its manifest hashes.
The command line is ``tfopt bundle <results_dir>`` and ``tfopt bundle --check <bundle>``. TFOpt's counterpart of
``kinopt.bundle``, for the TF model (mRNA targets, TF weights α, TF-component weights β with their Source).
"""
from tfopt.bundle.build import DEFAULT_MAX_INPUT_BYTES, TFOPT_DOI, build_tables, make_bundle
from tfopt.bundle.contract import (BUNDLE_SCHEMA, CONTRACT_DIR, SUPPORTED_SCHEMAS, BundleCheck, check_bundle,
                                   load_contract, validate_manifest)

__all__ = ["BUNDLE_SCHEMA", "CONTRACT_DIR", "DEFAULT_MAX_INPUT_BYTES", "SUPPORTED_SCHEMAS", "TFOPT_DOI", "BundleCheck",
           "build_tables", "check_bundle", "load_contract", "make_bundle", "validate_manifest"]
