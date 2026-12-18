"""Guard the >=3.10 Python floor (issue #4004).

These tests fail if packaging metadata, CI matrices, docs, or the lockfile
drift back to Python 3.9, and smoke-test the public API on the running
interpreter, which in CI includes the 3.10 floor itself.
"""

import ast
import importlib.metadata
import re
import subprocess
import sys
from pathlib import Path
from typing import Concatenate, ParamSpec, TypeGuard

import pymilvus
import pytest
from pymilvus.client.dql import DQLRequest
from pymilvus.client.search_request import SearchRequest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


class TestPythonVersionFloor:
    def test_running_interpreter_meets_floor(self):
        assert sys.version_info >= (
            3,
            10,
        ), f"PyMilvus requires Python >=3.10, running {sys.version.split()[0]}"

    def test_pyproject_requires_python_is_310(self):
        text = _read("pyproject.toml")
        match = re.search(r"""^requires-python\s*=\s*['"]([^'"]+)['"]""", text, re.MULTILINE)
        assert match is not None, "requires-python missing from pyproject.toml"
        assert match.group(1) == ">=3.10"

    def test_pyproject_has_no_39_classifier_or_floor(self):
        text = _read("pyproject.toml")
        assert "Programming Language :: Python :: 3.9" not in text
        assert ">=3.9" not in text
        assert "python_version<'3.10'" not in text
        assert "python_version < '3.10'" not in text

    def test_pyproject_dependency_groups_use_310_floor(self):
        text = _read("pyproject.toml")
        assert 'codegen = { requires-python = ">=3.10,<3.14" }' in text
        assert 'release = { requires-python = ">=3.10" }' in text

    def test_lint_targets_do_not_exceed_floor(self):
        # Black/ruff targets intentionally stay conservative (py38) to avoid
        # unrelated mass-reformatting; they must never exceed the >=3.10 floor
        # in a way that would break 3.10, and must not reference 3.9-era py39.
        text = _read("pyproject.toml")
        assert "py39" not in text
        assert "target-version = ['py38']" in text  # black
        assert 'target-version = "py38"' in text  # ruff

    def test_installed_metadata_requires_python(self):
        try:
            dist = importlib.metadata.distribution("pymilvus")
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("pymilvus distribution metadata not installed in this env")
        assert dist.metadata["Requires-Python"] == ">=3.10"
        classifiers = dist.metadata.get_all("Classifier") or []
        assert "Programming Language :: Python :: 3.9" not in classifiers
        assert "Programming Language :: Python :: 3.10" in classifiers

    def test_makefile_codegen_python_floor(self):
        assert "CODEGEN_PYTHON = >=3.10,<3.14" in _read("Makefile")

    def test_readme_states_310(self):
        readme = _read("README.md")
        assert "Python 3.10+" in readme
        assert "Python 3.9" not in readme

    @pytest.mark.parametrize(
        "workflow",
        [
            ".github/workflows/pull_request.yml",
            ".github/workflows/code_checker.yml",
            ".github/workflows/check_milvus_proto.yml",
        ],
    )
    def test_ci_matrices_use_310_not_39(self, workflow):
        text = _read(workflow)
        assert "3.10" in text, f"{workflow} should test the 3.10 floor"
        matrix = re.search(r"python-version:\s*\[([^\]]+)\]", text)
        assert matrix is not None, f"{workflow} has no python-version matrix"
        assert "3.9" not in matrix.group(1)

    def test_uvlock_requires_python_is_310(self):
        lock = _read("uv.lock")
        first = lock.splitlines()[2] if len(lock.splitlines()) > 2 else ""
        assert 'requires-python = ">=3.10"' in lock.split("[[package]]")[0]
        assert 'requires-python = ">=3.9"' not in lock.split("[[package]]")[0]
        assert first  # header parsed; keeps the split assertion above honest

    def test_no_39_references_in_shipped_config(self):
        """Non-lockfile config/docs/code must not advertise 3.9 support."""
        checked = [
            "pyproject.toml",
            "Makefile",
            "README.md",
            ".github/workflows/pull_request.yml",
            ".github/workflows/code_checker.yml",
            ".github/workflows/check_milvus_proto.yml",
        ]
        for rel in checked:
            assert "3.9" not in _read(rel), f"{rel} still references Python 3.9"


class TestPublicApiOn310:
    """Smoke tests that core 3.10-era public API still imports and behaves."""

    def test_pymilvus_imports_and_version(self):
        assert isinstance(pymilvus.__version__, str) and pymilvus.__version__

    def test_search_request_keyword_only_contract(self):
        req = SearchRequest("papers", data=[[0.1, 0.2]])
        assert req.collection_name == "papers"
        assert req.limit == 10
        with pytest.raises(TypeError):
            SearchRequest("papers", [[0.1, 0.2]])  # data is keyword-only

    def test_dql_request_is_abstract_on_310(self):
        with pytest.raises(TypeError):
            DQLRequest("papers")

    def test_stdlib_310_typing_available(self):
        # ParamSpec/Concatenate/TypeGuard entered stdlib typing in 3.10.
        assert ParamSpec("P") is not None
        assert Concatenate[int, ParamSpec("P")] is not None
        assert TypeGuard[int] is not None

    def test_runtime_import_needs_no_typing_extensions(self):
        for mod in ("pymilvus.client.dql", "pymilvus.client.search_request"):
            src = Path(REPO_ROOT / mod.replace(".", "/")).with_suffix(".py")
            tree = ast.parse(src.read_text(encoding="utf-8"))
            for child in ast.walk(tree):
                if isinstance(child, ast.ImportFrom):
                    assert child.module != "typing_extensions", mod
        code = (
            "import sys\n"
            "sys.modules['typing_extensions'] = None\n"
            "import pymilvus.client.dql as dql_mod\n"
            "import pymilvus.client.search_request as sr_mod\n"
            "req = sr_mod.SearchRequest('col', data=[[0.1, 0.2]])\n"
            "assert isinstance(req, dql_mod.DQLRequest)\n"
            "assert sys.version_info >= (3, 10)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(REPO_ROOT),
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
