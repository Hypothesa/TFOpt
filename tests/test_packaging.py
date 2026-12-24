"""Packaging (KinOpt 0.11 parity): bounded dependencies at the validated versions, the distribution layout, the
version, and the console entry points."""
from importlib.metadata import version
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")
pytest.importorskip("packaging.requirements")
from packaging.requirements import Requirement  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
#: Agreed upper bounds: the next major version (jax/jaxlib < 0.13 as KinOpt).
UPPER = {"numpy": "3", "pandas": "4", "scipy": "2", "scikit-learn": "2", "jax": "0.13", "jaxlib": "0.13",
         "jaxopt": "1", "matplotlib": "4", "seaborn": "1", "plotly": "8", "openpyxl": "4", "xlsxwriter": "4",
         "networkx": "4", "pyarrow": "27", "jinja2": "4"}


def _requirements():
    return {Requirement(d).name.lower(): Requirement(d) for d in PYPROJECT["project"]["dependencies"]}


def test_every_dependency_has_a_lower_bound_at_the_validated_version():
    for name, req in _requirements().items():
        lower = [s.version for s in req.specifier if s.operator == ">="]
        assert lower, f"{name} has no lower bound"
        assert lower[0] == version(name), f"{name}: lower bound {lower[0]}, validated {version(name)}"


def test_project_metadata_and_the_viz_extra():
    """The extras table comes after [project]'s own keys: keys below a table header belong to that table."""
    project = PYPROJECT["project"]
    assert project["keywords"] and project["classifiers"] and project["readme"] == "README.md"
    extras = project["optional-dependencies"]
    assert set(extras) == {"viz"}
    assert {Requirement(r).name for r in extras["viz"]} == {"pydot", "gravis", "setuptools"}
    for r in extras["viz"]:
        assert [s for s in Requirement(r).specifier if s.operator == ">="], r


def test_agreed_upper_bounds():
    reqs = _requirements()
    for name, req in reqs.items():
        assert name in UPPER, f"{name}: no agreed upper bound"
        assert [s.version for s in req.specifier if s.operator == "<"] == [UPPER[name]], name


def test_validated_environment_satisfies_every_requirement():
    for name, req in _requirements().items():
        assert req.specifier.contains(version(name), prereleases=True), f"{name} {version(name)} not in {req}"


def test_imported_third_party_packages_are_declared():
    """Every third-party import of the shipped code is a dependency (gravis is optional, imported on use)."""
    import ast
    import sys
    declared = {"sklearn" if n == "scikit-learn" else n for n in _requirements()} | {"jaxlib"}
    optional = {"gravis", "pydot"}  # optional viz extras, imported on use
    found = set()
    for path in (ROOT / "tfopt").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
            found |= {n.split(".")[0] for n in names}
    third = found - set(sys.stdlib_module_names) - {"tfopt", "config_loader"}
    assert third <= declared | optional, third - declared - optional


def test_optional_dependencies_of_pandas_that_tfopt_uses_are_declared():
    """pandas imports some packages only when a feature needs them; a pip install has only the declared ones (found
    by the clean-install smoke test: the LaTeX tables of every run, DataFrame.to_latex, need Jinja2; openpyxl and
    xlsxwriter read and write the workbook; pyarrow writes Parquet)."""
    uses = {"jinja2": ("tfopt/local/exporter/latexit.py", ".to_latex("),
            "openpyxl": ("tfopt/api.py", "read_excel"), "xlsxwriter": ("tfopt/local/exporter/sheetutils.py", "xlsxwriter"),
            "pyarrow": ("tfopt/bundle/build.py", "parquet")}
    for name, (path, marker) in uses.items():
        assert marker in (ROOT / path).read_text(), (path, marker)
        assert name in _requirements(), f"{name} is needed by {path} but not a dependency"


def test_distribution_layout_and_version():
    import tfopt
    assert PYPROJECT["project"]["name"] == "tfopt" and tfopt.__version__ == PYPROJECT["project"]["version"]
    assert PYPROJECT["tool"]["setuptools"]["packages"]["find"]["include"] == ["tfopt", "tfopt.*"]
    assert PYPROJECT["project"]["scripts"]["tfopt-local"] == "tfopt.local.__main__:console_main"
    # shipped code imports only tfopt.* (processing/ is a repository alias of tfopt.processing)
    import ast
    for path in (ROOT / "tfopt").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module.split(".")[0] not in {"processing", "config", "scripts", "app"}, (path, node.module)


def test_console_scripts_license_and_package_data():
    scripts = PYPROJECT["project"]["scripts"]
    assert scripts == {"tfopt": "tfopt.cli:console_main", "tfopt-local": "tfopt.local.__main__:console_main",
                       "tfopt-app": "tfopt.app.__main__:console_main"}
    assert PYPROJECT["project"]["license"] == "BSD-3-Clause" and PYPROJECT["project"]["license-files"] == ["LICENSE", "THIRD_PARTY.md"]
    assert (ROOT / "LICENSE").read_text().startswith("BSD 3-Clause License")
    assert "Copyright (c) 2025-2026, Philomina Lillie Normann and Abhinav Mishra" in (ROOT / "LICENSE").read_text()
    data = PYPROJECT["tool"]["setuptools"]["package-data"]
    assert data["tfopt.bundle"] == ["contract/*/*.json"] and list((ROOT / "tfopt/bundle/contract").glob("*/*.json"))
    assert all(list((ROOT / "tfopt/app/static").glob(p.split("/")[1])) for p in data["tfopt.app"])


def test_third_party_and_terms():
    """THIRD_PARTY.md lists every runtime dependency and the phoskintime-vis notice; the terms of use exist; the
    removed files stay removed."""
    third = (ROOT / "THIRD_PARTY.md").read_text().lower()
    names = {"numpy", "pandas", "scipy", "scikit-learn", "jax", "jaxlib", "jaxopt", "matplotlib", "seaborn",
             "plotly", "openpyxl", "xlsxwriter", "networkx", "pyarrow", "jinja2"}
    assert names == set(_requirements())
    for name in names:
        assert name in third, name
    assert "copyright (c) 2026, biovisforge" in third and "tfopt/app/static/app.css" in third
    assert (ROOT / "TERMS_OF_USE.md").read_text().startswith("# Terms of Use")
    for removed in ("Dockerfile", ".dockerignore", "CONTRIBUTING.md"):
        assert not (ROOT / removed).exists(), removed


def test_pyarrow_range_admits_wheels_for_new_pythons():
    """pyarrow 19.0.1 (pixi.lock) has wheels only up to CPython 3.13; with `<20`, `pip install tfopt` on Python 3.14+
    had to build pyarrow from source and failed (v0.2.0's second publish run, ubuntu-26.04). The range must admit a
    release with 3.14/3.15 wheels (26.0.1, validated by a clean install on Python 3.14)."""
    req = _requirements()["pyarrow"]
    assert req.specifier.contains("19.0.1") and req.specifier.contains("26.0.1"), req
