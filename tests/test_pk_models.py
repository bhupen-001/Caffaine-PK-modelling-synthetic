import numpy as np
from src.pk_models import one_compartment_oral, two_compartment_oral


def test_one_compartment_nonnegative_and_zero_at_dose_time():
    t = np.array([0.0, 0.5, 1.0, 2.0, 8.0])
    c = one_compartment_oral(t, 100.0, 1.6, 5.5, 40.0)
    assert c[0] == 0.0
    assert np.all(c >= 0.0)
    assert np.all(np.isfinite(c))


def test_two_compartment_nonnegative_and_zero_at_dose_time():
    t = np.array([0.0, 0.5, 1.0, 2.0, 8.0])
    c = two_compartment_oral(t, 100.0, 1.6, 5.5, 2.0, 30.0, 60.0)
    assert c[0] == 0.0
    assert np.all(c >= 0.0)
    assert np.all(np.isfinite(c))
