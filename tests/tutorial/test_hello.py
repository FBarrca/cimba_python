import cimba as cb

from tutorial import hello


def test_hello_distinguishes_package_and_engine_versions(capsys):
    hello.main()

    greeting = capsys.readouterr().out
    assert f"PyCimba {cb.__version__}" in greeting
    assert f"Cimba engine {cb.engine_version()}" in greeting
