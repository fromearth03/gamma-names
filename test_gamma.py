import numpy as np

import gamma


def test_classes_ignore_case_and_spaces():
    assert gamma.kind(["PSR  ", "bll", "", "unk", "snr"]).tolist() == ["pulsar", "galaxy", "unknown", "unknown", "other"]


def test_same_source_needs_touching_error_circles():
    kind = [("RAJ2000", float), ("DEJ2000", float), ("Conf_95_SemiMajor", float)]
    old = np.array([(10.0, 20.0, 0.1), (50.0, -30.0, 0.1)], kind)
    new = np.array([(50.0, -31.0, 0.1), (10.05, 20.05, 0.1)], kind)
    row, same = gamma.same_source(old, new)
    assert row.tolist() == [1, 0] and same.tolist() == [True, False]


def test_description_does_not_use_the_identity():
    rng = np.random.default_rng(0)
    names = ["Signif_Curve", "PowerLaw_Index", "Variability_Index", "Signif_Avg", "Energy_Flux100", "Pivot_Energy", "GLAT"] + [f"nuFnu{b}" for b in gamma.BANDS_2015]
    cat = {n: rng.uniform(1, 2, 5) for n in names}  # no class or association columns at all
    out = gamma.describe(cat, "2015")
    assert np.isfinite(out.to_numpy()).all() and len(out) == 5


def test_report_counts():
    out = gamma.report(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert (out["pulsars_found"], out["galaxies_called_pulsar"]) == (1, 1)
