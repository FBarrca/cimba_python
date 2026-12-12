import numpy as np

import cimba as cb
from tutorial.tut_1_7 import print_sweep, sweep_rho


def test_command_line_sweep_shape():
    rhos, values = sweep_rho(replications=1, duration=1_000,
                             warmup=10, seed=17)
    assert rhos.shape == (39,)
    assert values.shape == (39, 1)
    assert values[0, 0] >= 0


def test_sweep_reports_standard_error_or_student_interval(capsys):
    rhos = np.array([.5])
    samples = cb.Samples(np.array([[2., 4.]]))
    print_sweep(rhos, samples, intervals=False)
    assert "1.0000" in capsys.readouterr().out
    print_sweep(rhos, samples, intervals=True)
    assert "12.7062" in capsys.readouterr().out
    print_sweep(rhos, cb.Samples(samples.values[:, :1]), intervals=True)
    assert "nan" in capsys.readouterr().out
