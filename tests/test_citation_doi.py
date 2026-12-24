"""TFOpt's Zenodo DOI is in CITATION.cff, the README badge and the docs (as KinOpt; concept DOI: all versions)."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
CONCEPT_DOI = "10.5281/zenodo.24690567"
VERSION_DOIS = {"0.2.0": "10.5281/zenodo.24690568", "0.3.0": "10.5281/zenodo.25543058",
                "0.3.1": "10.5281/zenodo.25543662", "0.3.2": "10.5281/zenodo.25545612",
                "0.3.3": "10.5281/zenodo.25586448"}  # one exists only after its release


def test_citation_cff_has_the_doi():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["doi"] == CONCEPT_DOI
    assert cff["version"] == "0.4.0"
    assert {"type": "doi", "value": CONCEPT_DOI, "description": "TFOpt (all versions)"} in cff["identifiers"]
    for version, doi in VERSION_DOIS.items():
        assert {"type": "doi", "value": doi, "description": f"TFOpt {version}"} in cff["identifiers"]


def test_readme_and_docs_name_the_doi_of_all_versions():
    for path in ("README.md", "docs/index.md"):
        text = (ROOT / path).read_text()
        assert f"https://doi.org/{CONCEPT_DOI}" in text, path


def test_readme_has_the_doi_badge():
    readme = (ROOT / "README.md").read_text()
    assert f"https://zenodo.org/badge/DOI/{CONCEPT_DOI}.svg" in readme
    assert "No KinOpt DOI is asserted" not in readme
