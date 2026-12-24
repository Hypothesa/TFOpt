"""GitHub workflows (KinOpt parity): tests on pushes and pull requests with the required check id `test`; Pages
builds and deploys in separate jobs; releases are tag-triggered with PyPI trusted publishing."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    return data, data.get("on", data.get(True))  # YAML 1.1 reads the key `on` as True


def test_test_workflow_runs_on_push_and_pull_request_with_the_required_check_id():
    data, on = _load("test.yml")
    assert "pull_request" in on and "push" in on
    assert list(data["jobs"]) == ["test", "pip-pandas3"] and "name" not in data["jobs"]["test"]  # ruleset: "test"
    steps = " ".join(str(s.get("run", "")) for s in data["jobs"]["test"]["steps"])
    for command in ("check-import", "pixi run -e dev test", "docs-build", "tfopt-local"):
        assert command in steps, command
    # pip users' TFOpt (#28): the wheel built from pyproject.toml with the viz extra, pandas 3, the suite
    pip = " ".join(str(s.get("run", "")) for s in data["jobs"]["pip-pandas3"]["steps"])
    assert 'pip install ".[viz]" "pandas>=3.1.2,<4"' in pip and "python -m pytest" in pip


def test_pages_deploy_runs_in_its_own_job_after_the_upload():
    data, _ = _load("deploy-docs.yml")
    jobs = data["jobs"]
    build = next(j for j in jobs.values() if any("upload-pages-artifact" in str(s.get("uses", "")) for s in j["steps"]))
    deploy_name, deploy = next((n, j) for n, j in jobs.items()
                               if any("deploy-pages" in str(s.get("uses", "")) for s in j["steps"]))
    assert deploy is not build
    build_name = next(n for n, j in jobs.items() if j is build)
    assert deploy.get("needs") in (build_name, [build_name])
    assert deploy["environment"]["name"] == "github-pages"


def test_release_is_tag_triggered_checked_and_published_by_trusted_publishing():
    data, on = _load("publish.yml")
    assert on["push"]["tags"] == ["v*"]
    release = " ".join(str(s.get("run", "")) for s in data["jobs"]["release"]["steps"])
    assert "tools/check_release.py" in release and "build-package" in release and "twine check" in release
    pypi = data["jobs"]["pypi"]
    assert pypi["needs"] == "release" and pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    assert any("pypa/gh-action-pypi-publish" in str(s.get("uses", "")) for s in pypi["steps"])


def test_every_pixi_task_in_the_workflows_exists_in_its_environment():
    """`pixi run -e ENV TASK` fails if ENV cannot see TASK. v0.2.0's first publish run stopped there: the publish
    environment has no-default-feature, so the [tasks] of the default feature (build-package) were not in it."""
    import re
    import tomllib
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    envs = pixi["environments"]
    default_tasks = set(pixi.get("tasks", {}))

    def tasks_of(env):
        spec = envs.get(env, {}) if env != "default" else {}
        spec = {"features": spec} if isinstance(spec, list) else spec
        names = set() if spec.get("no-default-feature") else set(default_tasks)
        for feature in spec.get("features", []):
            names |= set(pixi.get("feature", {}).get(feature, {}).get("tasks", {}))
        return names

    seen = 0
    for wf in (ROOT / ".github/workflows").glob("*.yml"):
        for env, word in re.findall(r"pixi run (?:--frozen )?-e (\S+) (\S+)", wf.read_text()):
            assert env == "default" or env in envs, (wf.name, env)
            if word in ("python", "twine", "zensical", "pytest", "git"):  # a command, not a task
                continue
            assert word in tasks_of(env), f"{wf.name}: task {word!r} is not available in environment {env!r}"
            seen += 1
    assert seen > 0
