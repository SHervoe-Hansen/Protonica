"""
The pages of the documentation against the package.

The reference holds what a script is written with, by task (``docs/api``), and the modules that this is
built from have pages of their own (``docs/internals``). A module that has no page, or a class of the top
level that is on none, is missed by nobody when the pages are built, so it is asked here.
"""
import ast
import importlib
import inspect
import io
import os
import pkgutil
import re

import pytest

import protonica

_DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "docs")

pytestmark = pytest.mark.skipif(not os.path.isdir(_DOCS), reason="the documentation comes with the repository, not with the installed package")


def _directives(folder):
    """What the pages of a folder describe: ``{module: names left out}`` and the names described singly."""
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


def test_what_a_script_uses_is_in_the_reference():
    modules, names = _directives("api")
    for name in protonica.__all__:
        thing = getattr(protonica, name)
        module = getattr(thing, "__module__", "protonica")      # DATA_DIR is a path, and has none of ours
        if not module.startswith("protonica"):
            module = "protonica"
        assert module in modules or f"{module}.{name}" in names, name


@pytest.mark.parametrize("folder", ["api", "internals"])
def test_what_a_page_leaves_out_is_described_on_another(folder):
    modules, _names = _directives(folder)
    singly = _directives("api")[1]
    for module, left_out in modules.items():
        for name in left_out:                                  # a method that is OpenMM's is no loss
            assert f"{module}.{name}" in singly or not hasattr(importlib.import_module(module), name), name
    # And nothing is described twice, which Sphinx would complain of.
    for name in singly:
        module, _, attribute = name.rpartition(".")
        assert hasattr(importlib.import_module(module), attribute), name
        for pages in (_directives("api")[0], _directives("internals")[0]):
            assert module not in pages or attribute in pages[module], name


def _codeOf(page):
    """The lines of a page's code blocks, with their numbers. (A directive, ```{seealso}, holds prose.)"""
    language = None
    with open(page, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            fence = re.match(r"\s*(?:`{3,}|~{3,})\s*(\S*)", line)
            if fence:
                language = None if language is not None else fence.group(1)
            elif language is not None and not language.startswith("{"):
                yield number, line.rstrip("\n")


def test_code_fits_into_the_column_of_the_pages():
    # A line of more than ninety characters is cut off at the edge, with a bar to scroll by. (An address cannot be broken.)
    pages = [os.path.join(folder, name) for folder in ("", "guide", "theory", "supercomputers") for name in os.listdir(os.path.join(_DOCS, folder))
             if name.endswith(".md")]
    assert len(pages) > 25
    assert [] == [f"{page}:{number}: {len(line)} characters" for page in pages for number, line in _codeOf(os.path.join(_DOCS, page))
                  if len(line) > 90 and "https://" not in line]


def _docstrings():
    """The docstrings that the reference shows: ``(where, how far the page sets it in, text)``."""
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


def test_the_examples_of_a_docstring_fit_into_their_column():
    # The text of a function is set in by four characters, and that of a method by eight.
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


def test_the_type_of_what_is_returned_is_not_torn_apart():
    # Napoleon takes what stands before a colon for a name: "dict of {str: str}" becomes a value "dict of {str" of the type "str}".
    torn = []
    for where, _depth, text in _docstrings():
        for line in re.findall(r"^(?:Returns|Yields)\n-+\n(.*)$", text, re.M):
            if ":" in re.sub(r":\w+:`[^`]*`|``.*?``", "", line) and not re.match(r"[\w*]+(, [\w*]+)* : ", line):
                torn.append(f"{where}: {line}")
    assert torn == []


def test_the_table_of_a_validation_looks_as_the_guide_shows_it():
    from protonica.calibration import _validation as validation

    def titrated(residue, channel, model, found, error, transitions, offset):
        return validation.ChannelValidation("X", residue, channel, model, found, error, model, 0.5, 0.01, 450, transitions, "equilibrated within error", offset,
                                            -100.0, 298.15, "")
    printed = io.StringIO()
    validation._printValidation([titrated("CYS", "default", 8.5, 8.45, 0.07, 118, 0.01), titrated("HIP", "HD1", 6.5, 6.55, 0.08, 131, 0.04),
                                 titrated("HIP", "HE2", 7.1, 6.98, 0.12, 52, 0.04)], printed)
    with open(os.path.join(_DOCS, "guide", "calibration.md"), encoding="utf-8") as handle:
        assert f"```text\n{printed.getvalue()}```" in handle.read()
