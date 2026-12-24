"""TFOpt: transcription-factor regulatory modeling.

Originally developed by Philomina Lillie Normann; extended and refined by Abhinav Mishra.
"""
import jax
jax.config.update("jax_enable_x64", True)


def _version():
    """The version: pyproject.toml in a clone, else the installed package metadata (as kinopt.__version__)."""
    from pathlib import Path
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        import tomllib
        project = tomllib.loads(pyproject.read_text()).get("project", {})
        if project.get("name") == "tfopt":
            return project["version"]
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("tfopt")
    except PackageNotFoundError:  # pragma: no cover
        return "0+unknown"


__version__ = _version()


def __getattr__(name):
    """``tfopt.TFOpt`` (tfopt.facade), imported on first use."""
    if name == "TFOpt":
        from tfopt.facade import TFOpt
        return TFOpt
    raise AttributeError(f"module 'tfopt' has no attribute {name!r}")
