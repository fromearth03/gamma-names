"""Give names to unknown gamma-ray sources, and check the answers against history.

NASA's Fermi telescope sees thousands of gamma-ray sources. Most turn out to be active galaxies or pulsars, but about
a third have no known identity. This project learns from the sources that had a name in the 2015 catalogue, guesses the
rest, and scores the guesses on the sources that astronomers identified in the years after.

Data: Fermi LAT source catalogues 3FGL (2015) and 4FGL-DR4 (2023), NASA Fermi Science Support Center.
"""
import json
import pathlib
import urllib.request

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "https://fermi.gsfc.nasa.gov/ssc/data/access/lat/"
FILES = {"2015": "4yr_catalog/gll_psc_v16.fit", "2023": "14yr_catalog/gll_psc_v35.fit"}
DATA, OUT = pathlib.Path("data"), pathlib.Path("results")
GALAXY = {"bll", "fsrq", "bcu", "rdg", "agn", "nlsy1", "css", "ssrq", "sey"}
PULSAR = {"psr", "msp"}
BANDS_2015 = ["100_300", "300_1000", "1000_3000", "3000_10000", "10000_100000"]


def catalogue(year):
    DATA.mkdir(exist_ok=True)
    path = DATA / FILES[year].split("/")[1]
    if not path.exists():
        urllib.request.urlretrieve(BASE + FILES[year], path)
    with fits.open(path) as file:
        return file[1].data.copy()


def kind(classes):
    """Classes are upper case for firm identifications and lower case for likely ones. Both count."""
    def one(text):
        text = str(text).strip().lower()
        return "galaxy" if text in GALAXY else "pulsar" if text in PULSAR else "unknown" if text in ("", "unk") else "other"
    return np.array([one(c) for c in classes])


def direction(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)


def same_source(old, new):
    """For every old source: row of the nearest new source, and whether the two error circles touch."""
    distance, row = cKDTree(direction(new["RAJ2000"], new["DEJ2000"])).query(direction(old["RAJ2000"], old["DEJ2000"]))
    degrees = np.degrees(2 * np.arcsin(distance / 2))
    size = lambda d: np.nan_to_num(np.asarray(d["Conf_95_SemiMajor"], float), nan=0.1)
    return row, degrees < np.minimum(size(old) + size(new)[row], 0.5)


def describe(cat, year):
    """Numbers measured by the telescope only. Nothing here depends on whether the source has been identified."""
    number = lambda name: np.asarray(cat[name], float)
    if year == "2015":
        energy = np.stack([number(f"nuFnu{b}") for b in BANDS_2015], 1)
        curve, slope = number("Signif_Curve"), number("PowerLaw_Index")
    else:
        energy = np.asarray(cat["nuFnu_Band"], float)
        curve, slope = number("LP_SigCurv"), number("PL_Index")
    energy = np.maximum(np.nan_to_num(energy), 1e-20)
    out = pd.DataFrame({"curvature": curve, "variability": np.log10(np.maximum(number("Variability_Index"), 1)),
                        "slope": slope, "strength": np.log10(np.maximum(number("Signif_Avg"), 1)),
                        "energy_flux": np.log10(number("Energy_Flux100")), "pivot_energy": np.log10(number("Pivot_Energy"))})
    out["curvature_per_strength"] = out.curvature / number("Signif_Avg")
    for i in range(energy.shape[1] - 1):
        out[f"hardness_{i + 1}"] = (energy[:, i + 1] - energy[:, i]) / (energy[:, i + 1] + energy[:, i])
    out["latitude"] = np.abs(number("GLAT"))
    return out


class Trees:
    def fit(self, x, y):
        self.models = [lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=8, min_child_samples=15, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.6, reg_lambda=2.0, class_weight="balanced", verbose=-1, seed=s).fit(x, y) for s in range(5)]
        return self

    def predict_proba(self, x):
        return np.mean([m.predict_proba(x) for m in self.models], 0)


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def cross_check(build, x, y):
    """Score for every known source from a model that did not see it (5 parts)."""
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
        out[b] = build().fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1]
    return out


def auc_range(y, score, repeats=1000):
    rng, values = np.random.default_rng(0), []
    for _ in range(repeats):
        pick = rng.integers(0, len(y), len(y))
        if 0 < y[pick].sum() < len(y):
            values.append(roc_auc_score(y[pick], score[pick]))
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def report(y, score, cut):
    call = score >= cut
    return {"auc": round(float(roc_auc_score(y, score)), 3), "auc_95_range": auc_range(y, score),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, call)), 3),
            "pulsars_found": int((call & (y == 1)).sum()), "pulsars": int(y.sum()), "galaxies_called_pulsar": int((call & (y == 0)).sum()), "galaxies": int((y == 0).sum())}


def main():
    OUT.mkdir(exist_ok=True)
    old, new = catalogue("2015"), catalogue("2023")
    then, x = kind(old["CLASS1"]), describe(old, "2015")
    row, same = same_source(old, new)
    now = np.where(same, kind(new["CLASS1"])[row], "lost")
    known = np.isin(then, ["galaxy", "pulsar"])
    later = (then == "unknown") & np.isin(now, ["galaxy", "pulsar"])
    y, truth = (then[known] == "pulsar").astype(int), (now[later] == "pulsar").astype(int)
    everything = [c for c in x if c != "latitude"]
    methods = {"curvature only": (linear, ["curvature"]), "curvature and variability": (linear, ["curvature", "variability"]),
               "logistic regression": (linear, everything), "boosted trees": (Trees, everything),
               "boosted trees and sky latitude": (Trees, everything + ["latitude"])}
    unknown = then == "unknown"
    result = {"known_in_2015": {"galaxies": int((y == 0).sum()), "pulsars": int(y.sum())}, "unknown_in_2015": int(unknown.sum()),
              "what_happened_to_them_by_2023": {k: int((now[unknown] == k).sum()) for k in ("galaxy", "pulsar", "other", "unknown", "lost")}, "methods": {}}
    keep = {}
    for name, (build, columns) in methods.items():
        inside = cross_check(build, x.loc[known, columns], y)
        cut = max(np.quantile(inside, np.linspace(0.02, 0.98, 200)), key=lambda c: balanced_accuracy_score(y, inside >= c))
        outside = build().fit(x.loc[known, columns], y).predict_proba(x.loc[later, columns])[:, 1]
        result["methods"][name] = {"known_sources_cross_check": report(y, inside, cut), "identified_later": report(truth, outside, cut)}
        keep[name] = outside
        print(name, json.dumps(result["methods"][name]), flush=True)
    # Unknown sources are fainter than known ones, which is one reason the second score is lower.
    result["median_strength_sigma"] = {"known": round(float(np.median(old["Signif_Avg"][known])), 1), "identified_later": round(float(np.median(old["Signif_Avg"][later])), 1)}

    # Today's unknown sources, ranked by a model that learned from everything named by 2023.
    x_new, state = describe(new, "2023"), kind(new["CLASS1"])
    named = np.isin(state, ["galaxy", "pulsar"])
    model = Trees().fit(x_new.loc[named, [c for c in x_new if c != "latitude"]], (state[named] == "pulsar").astype(int))
    open_cases = state == "unknown"
    table = pd.DataFrame({"source": [str(s).strip() for s in new["Source_Name"][open_cases]], "ra": np.asarray(new["RAJ2000"][open_cases], float).round(4),
                          "dec": np.asarray(new["DEJ2000"][open_cases], float).round(4), "galactic_latitude": np.asarray(new["GLAT"][open_cases], float).round(2),
                          "significance": np.asarray(new["Signif_Avg"][open_cases], float).round(1), "analysis_flags": np.asarray(new["Flags"][open_cases], int),
                          "pulsar_score": model.predict_proba(x_new.loc[open_cases, [c for c in x_new if c != "latitude"]])[:, 1].round(3)})
    table.sort_values("pulsar_score", ascending=False).to_csv(OUT / "unknown_sources_2023.csv", index=False)
    result["still_unknown_in_2023"] = {"sources": len(table), "score_above_0.9": int((table.pulsar_score > 0.9).sum()),
                                       "score_above_0.9_and_no_analysis_flag": int(((table.pulsar_score > 0.9) & (table.analysis_flags == 0)).sum())}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    names = list(methods)
    for shift, key, colour, label in ((-0.2, "known_sources_cross_check", "#9ecae1", "known sources, cross-check"), (0.2, "identified_later", "#d94801", "unknown in 2015, identified later")):
        values = [result["methods"][n][key]["auc"] for n in names]
        ranges = np.abs(np.array([result["methods"][n][key]["auc_95_range"] for n in names]).T - values)
        axes[0].barh(np.arange(len(names)) + shift, values, 0.38, xerr=ranges, color=colour, label=label, capsize=2)
    axes[0].set(yticks=range(len(names)), yticklabels=names, xlim=(0.5, 1), xlabel="AUC (0.5 = guessing)", title="The usual test looks better than reality")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.3, -0.12), ncol=2, frameon=False)
    for flag, colour, label in ((0, "#6baed6", "turned out to be a galaxy"), (1, "#d94801", "turned out to be a pulsar")):
        pick = np.flatnonzero(later)[truth == flag]
        axes[1].scatter(x.variability[pick], x.curvature[pick], s=16, color=colour, label=label, alpha=0.8)
    axes[1].set(xlabel="how much it varies (log10 of variability index)", ylabel="how curved its spectrum is (sigma)", title="Sources with no name in 2015")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUT / "history.png", dpi=130)


if __name__ == "__main__":
    main()
