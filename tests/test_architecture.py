"""Package boundaries and public/native API contracts."""

import ast
from importlib.util import resolve_name
from pathlib import Path

from cimba.engine.library import load


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "cimba"


def test_package_layers_and_module_names():
    pure = {"inputs", "modeling", "schema", "layout", "results", "analysis"}
    forbidden_pure = {"numba", "llvmlite", "ctypes"}
    forbidden_compiler = {"cimba.inputs", "cimba.experiments",
                          "cimba.results"}
    for path in PACKAGE.rglob("*.py"):
        assert path.name == "__init__.py" or not path.name.startswith("_"), path
        package = path.relative_to(PACKAGE).parts[0]
        tree = ast.parse(path.read_text(), filename=str(path))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                parent = ".".join(path.parent.relative_to(PACKAGE.parent).parts)
                module = resolve_name("." * node.level + (node.module or ""), parent)
                imports.append(module)
                imports.extend(f"{module}.{alias.name}" for alias in node.names)
        if package in pure:
            assert not any(name.split(".")[0] in forbidden_pure
                           for name in imports), path
        if path != PACKAGE / "__init__.py":
            assert not any(name == "cimba.analysis" or name.startswith("cimba.analysis.")
                           for name in imports), path
        if package == "compiler":
            if path.name != "numba_compat.py":
                assert not any(name == "numba.core" or
                               name.startswith("numba.core.")
                               for name in imports), path
            assert not any(name == edge or name.startswith(edge + ".")
                           for name in imports
                           for edge in forbidden_compiler), path
            assert not any(name.endswith(".Assembly")
                           for name in imports), path
        if package == "optimize":
            forbidden = {"numba", "llvmlite", "ctypes", "multiprocessing", "subprocess"}
            assert not any(name.split(".")[0] in forbidden for name in imports), path
        elif path != PACKAGE / "__init__.py":
            assert not any(name in {"cimba.optimize", "cimba.Optimization"}
                           or name.startswith("cimba.optimize.")
                           for name in imports), path


def test_windows_export_list_names_exist_in_native_library():
    exports = (PACKAGE / "native" / "cimba.def").read_text().splitlines()
    assert exports[0] == "EXPORTS"
    library = load()
    for name in exports[1:]:
        if name.strip():
            assert hasattr(library, name.strip()), name


def test_all_required_symbols_have_one_signature_and_a_windows_export():
    from cimba.engine.signatures import SIGNATURES
    from cimba.engine.symbols import external, llvm_signature

    exports = (PACKAGE / "native" / "cimba.def").read_text().split()[1:]
    assert len(set(exports)) == len(exports)
    assert set(SIGNATURES) <= set(exports)
    library = load()
    for name, (result, *arguments) in SIGNATURES.items():
        native = getattr(library, name)
        assert native.restype == result, name
        assert tuple(native.argtypes) == tuple(arguments), name
        assert len(llvm_signature(name).args) == len(arguments), name
        assert len(external(name).sig.args) == len(arguments), name


def test_installed_version_and_shipped_modules():
    from importlib.metadata import version
    from importlib.resources import files
    from importlib.util import find_spec
    import cimba as cb

    assert cb.__version__ == version("pycimba")
    assert (files(cb) / "py.typed").is_file()
    assert (files(cb) / "random" / "__init__.pyi").is_file()
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        assert find_spec(module) is not None, module
