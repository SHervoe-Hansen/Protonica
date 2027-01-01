"""
Tests that compare the documentation pages with the package.

The reference covers what is used to write a script, organized by task (``docs/api``). The modules
that these parts are built from have their own pages (``docs/internals``). Building the pages does
not report a module without a page, or a top-level class that is on no page, so this is checked
here.
"""
import ast
import importlib
import inspect
import io
import json
import os
import pkgutil
import re

import pytest

import protonica

_DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "docs")

pytestmark = pytest.mark.skipif(not os.path.isdir(_DOCS), reason="the documentation comes with the repository, not with the installed package")


def _directives(folder):
    """Return what the pages of a folder document: ``{module: names left out}`` and the names
    documented one by one."""
    modules, names = {}, []
    for page in sorted(os.listdir(os.path.join(_DOCS, folder))):
        with open(os.path.join(_DOCS, folder, page), encoding="utf-8") as handle:
            text = handle.read()
        for module, options in re.findall(r"^\.\. automodule:: (\S+)\n((?:   :.*\n)*)", text, re.M):
            left_out = re.search(r":exclude-members: (.*)", options)
            assert module not in modules, f"{module} is described twice"
            if ":no-members:" not in options:
                modules[module] = set(left_out.group(1).split(", ")) if left_out else set()
        names += re.findall(r"^\.\. auto(?:class|function|data):: (\S+)", text, re.M)
    return modules, names


def test_every_module_has_one_page():
    reference, internals = _directives("api")[0], _directives("internals")[0]
    modules = {f"protonica.{name}" for _finder, name, _package in pkgutil.iter_modules(protonica.__path__)
               if name != "tests" and not name.startswith("_")}
    assert set(reference) | set(internals) == modules
    assert not set(reference) & set(internals)


def test_public_names_are_in_the_api_reference():
    modules, names = _directives("api")
    for name in protonica.__all__:
        thing = getattr(protonica, name)
        module = getattr(thing, "__module__", "protonica")      # DATA_DIR is a path and has no module of this package
        if not module.startswith("protonica"):
            module = "protonica"
        assert module in modules or f"{module}.{name}" in names, name


@pytest.mark.parametrize("folder", ["api", "internals"])
def test_excluded_members_are_documented_elsewhere(folder):
    modules, _names = _directives(folder)
    singly = _directives("api")[1]
    for module, left_out in modules.items():
        for name in left_out:                                  # leaving out a method of OpenMM loses nothing
            assert f"{module}.{name}" in singly or not hasattr(importlib.import_module(module), name), name
    # Nothing is documented twice, which Sphinx would report.
    for name in singly:
        module, _, attribute = name.rpartition(".")
        assert hasattr(importlib.import_module(module), attribute), name
        for pages in (_directives("api")[0], _directives("internals")[0]):
            assert module not in pages or attribute in pages[module], name


def _codeOf(page):
    """Return the lines of the code blocks of a page, with their line numbers.

    A directive such as ```{seealso} contains prose."""
    language = None
    with open(page, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            fence = re.match(r"\s*(?:`{3,}|~{3,})\s*(\S*)", line)
            if fence:
                language = None if language is not None else fence.group(1)
            elif language is not None and not language.startswith("{"):
                yield number, line.rstrip("\n")


def test_code_in_pages_fits_column_width():
    # A line of more than 90 characters is cut off at the edge, with a scroll bar. Addresses cannot
    # be broken.
    pages = [os.path.join(folder, name) for folder in ("", "guide", "theory", "supercomputers") for name in os.listdir(os.path.join(_DOCS, folder))
             if name.endswith(".md")]
    assert len(pages) > 25
    assert [] == [f"{page}:{number}: {len(line)} characters" for page in pages for number, line in _codeOf(os.path.join(_DOCS, page))
                  if len(line) > 90 and "https://" not in line]


def _docstrings():
    """Return the docstrings shown in the reference, as ``(where, indentation on the page, text)``."""
    root = os.path.dirname(protonica.__file__)
    for folder, folders, names in os.walk(root):
        folders[:] = [name for name in folders if name not in ("tests", "data", "__pycache__")]
        for name in sorted(names):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            with open(path, encoding="utf-8") as handle:
                module = ast.parse(handle.read())
            things = [(os.path.relpath(path, root), 0, module)]
            while things:
                where, depth, thing = things.pop()
                if ast.get_docstring(thing):
                    yield where, depth, inspect.cleandoc(ast.get_docstring(thing))
                things += [(f"{where}: {own.name}", depth + 1, own) for own in thing.body
                           if isinstance(own, (ast.ClassDef, ast.FunctionDef)) and not own.name.startswith("_") and not isinstance(thing, ast.FunctionDef)]


def test_docstring_examples_fit_column_width():
    # The text of a function is indented by 4 characters, and that of a method by 8.
    long = []
    for where, depth, text in _docstrings():
        lines = text.split("\n")
        while lines:
            line = lines.pop(0)
            if line.endswith("::") or line.lstrip().startswith(".. code-block::"):
                margin, block = len(line) - len(line.lstrip()), []
                while lines and (not lines[0].strip() or len(lines[0]) - len(lines[0].lstrip()) > margin):
                    block.append(lines.pop(0))
                inset = min((len(own) - len(own.lstrip()) for own in block if own.strip()), default=0)
                long += [f"{where}: {own.strip()}" for own in block if len(own) - inset > 90 - 4 * depth]
    assert long == []


def test_return_types_are_not_split_at_a_colon():
    # Napoleon reads the text before a colon as a name. For example, "dict of {str: str}" becomes a
    # value "dict of {str" of the type "str}".
    torn = []
    for where, _depth, text in _docstrings():
        for line in re.findall(r"^(?:Returns|Yields)\n-+\n(.*)$", text, re.M):
            if ":" in re.sub(r":\w+:`[^`]*`|``.*?``", "", line) and not re.match(r"[\w*]+(, [\w*]+)* : ", line):
                torn.append(f"{where}: {line}")
    assert torn == []


def test_validation_table_matches_the_guide():
    from protonica.calibration import _validation as validation

    def titrated(residue, channel, model, found, error, transitions, offset):
        return validation.ChannelValidation("X", residue, channel, model, found, error, model, 0.5, 0.01, 450, transitions, "equilibrated within error", offset,
                                            -100.0, 298.15, "")
    printed = io.StringIO()
    validation._printValidation([titrated("CYS", "default", 8.5, 8.45, 0.07, 118, 0.01), titrated("HIP", "HD1", 6.5, 6.55, 0.08, 131, 0.04),
                                 titrated("HIP", "HE2", 7.1, 6.98, 0.12, 52, 0.04)], printed)
    with open(os.path.join(_DOCS, "guide", "calibration.md"), encoding="utf-8") as handle:
        assert f"```text\n{printed.getvalue()}```" in handle.read()


def test_zenodo_metadata_agrees_with_citation():
    # Zenodo reads this file when a release is published on GitHub. If the file is not valid, the
    # release is not archived.
    def words(name):
        with open(os.path.join(_DOCS, "..", name), encoding="utf-8") as handle:
            return " ".join(handle.read().split())
    record, citation = json.loads(words(".zenodo.json")), words("CITATION")
    authors = re.search(r"author = \{(.*?)\}, title", citation)[1].replace(r"{\o}", "ø").split(" and ")
    assert [creator["name"] for creator in record["creators"]] == authors
    assert all(creator["affiliation"] for creator in record["creators"])
    assert (record["upload_type"], record["license"], record["access_right"]) == ("software", "mit", "open")
    assert record["title"] in citation
    assert "version" not in record                             # Zenodo takes the version from the tag of the release
    for orcid in (creator["orcid"] for creator in record["creators"] if "orcid" in creator):
        assert re.fullmatch(r"(\d{4}-){3}\d{3}[\dX]", orcid), orcid
        total = 0
        for digit in orcid.replace("-", "")[:-1]:              # the last character is a check digit (ISO 7064, MOD 11-2)
            total = (total + int(digit)) * 2
        assert orcid[-1] == "0123456789X"[(12 - total % 11) % 11], f"{orcid} has a typing error"
