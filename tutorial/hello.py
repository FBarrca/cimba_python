"""Show the versions of PyCimba and its bundled Cimba engine."""

import cimba as cb


def main() -> None:
    print(f"Hello from PyCimba {cb.__version__} (Cimba engine {cb.engine_version()}).")


if __name__ == "__main__":
    main()
