import numpy as np
from src.nca import calculate_nca


def test_nca_returns_expected_fields():
    t = np.array([0, 1, 2, 4, 8, 12, 16, 24], dtype=float)
    c = np.array([0, 1.0, 1.4, 1.0, 0.55, 0.30, 0.17, 0.07])
    result = calculate_nca(t, c, dose_mg=100.0, terminal_start_h=8.0)
    assert result["Cmax_mg_L"] == 1.4
    assert result["Tmax_h"] == 2.0
    assert result["half_life_h"] > 0
    assert result["AUC_0_inf_mg_h_L"] >= result["AUC_0_last_mg_h_L"]
