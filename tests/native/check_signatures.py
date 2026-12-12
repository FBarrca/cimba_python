"""Verify the Python ABI against actual definitions in a Linux debug build.

Run with `uv run --with pyelftools python tests/native/check_signatures.py
build/asan/libcimba_py.so`. This reads DWARF without loading the ASan library.
"""

import ctypes
from pathlib import Path
import sys

from elftools.dwarf.enums import ENUM_DW_ATE
from elftools.elf.elffile import ELFFile

from cimba.engine.signatures import SIGNATURES


ENCODINGS = {
    ENUM_DW_ATE["DW_ATE_float"]: "float",
    ENUM_DW_ATE["DW_ATE_signed"]: "int",
    ENUM_DW_ATE["DW_ATE_unsigned"]: "uint",
}


def native_type(entry):
    if "DW_AT_type" not in entry.attributes:
        return "void"
    item = entry.get_DIE_from_attribute("DW_AT_type")
    while item.tag in {"DW_TAG_typedef", "DW_TAG_const_type", "DW_TAG_volatile_type",
                       "DW_TAG_restrict_type"}:
        item = item.get_DIE_from_attribute("DW_AT_type")
    if item.tag == "DW_TAG_pointer_type":
        return f"ptr{8 * item.cu['address_size']}"
    if item.tag != "DW_TAG_base_type":
        raise ValueError(f"Unknown ABI type {item.tag}")
    kind = ENCODINGS[item.attributes["DW_AT_encoding"].value]
    return f"{kind}{8 * item.attributes['DW_AT_byte_size'].value}"


def host_type(ctype):
    if ctype is None:
        return "void"
    if ctype in (ctypes.c_void_p, ctypes.c_char_p):
        kind = "ptr"
    elif ctype is ctypes.c_double:
        kind = "float"
    else:
        kind = "int" if ctype(-1).value < 0 else "uint"
    return f"{kind}{8 * ctypes.sizeof(ctype)}"


def definitions(binary):
    for unit in ELFFile(binary).get_dwarf_info().iter_CUs():
        for entry in unit.get_top_DIE().iter_children():
            if (entry.tag != "DW_TAG_subprogram" or "DW_AT_declaration" in entry.attributes
                    or "DW_AT_name" not in entry.attributes):
                continue
            name = entry.attributes["DW_AT_name"].value.decode()
            if name in SIGNATURES:
                types = [native_type(entry)]
                for child in entry.iter_children():
                    if child.tag == "DW_TAG_formal_parameter":
                        types.append(native_type(child))
                    elif child.tag == "DW_TAG_unspecified_parameters":
                        types.append("...")
                yield name, types


def verify(path):
    with path.open("rb") as binary:
        native = dict(definitions(binary))
    errors = []
    for name, signature in SIGNATURES.items():
        expected = list(map(host_type, signature))
        if expected != native.get(name):
            errors.append(f"{name} has {native.get(name)}, Python expects {expected}")
    if errors:
        raise AssertionError("\n".join(errors))
    print(f"Verified {len(SIGNATURES)} native signatures in {path}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
