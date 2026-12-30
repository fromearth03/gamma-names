# gamma-names

![Sky map of 2,563 unidentified gamma-ray sources coloured by pulsar score](pictures/cover.webp)

NASA's Fermi telescope has found thousands of gamma-ray sources. Most turn out to be active galaxies or pulsars, but about a third have no known identity. Can a model name them, and would it have been right?

The test here uses history. The model learns only from the sources that already had a name in the 2015 catalogue. It is then scored on sources that were unknown in 2015 and were identified by astronomers before the 2023 catalogue.

![Scores on known sources compared with scores on sources identified later](results/history.png)

## Result

In 2015 there were 1,745 named galaxies, 167 named pulsars and 1,010 unknown sources. By 2023, 285 of the unknown ones had been identified as galaxies and 72 as pulsars.

| Method | AUC on known sources (cross-check) | AUC on sources identified later | 95% range | Pulsars found | Galaxies called pulsar |
|---|---|---|---|---|---|
| Spectrum curvature only | 0.928 | 0.853 | 0.798 to 0.905 | 43 of 72 | 25 of 285 |
| Curvature and variability | 0.970 | 0.845 | 0.788 to 0.894 | 48 of 72 | 39 of 285 |
| Logistic regression | 0.981 | 0.911 | 0.876 to 0.944 | 52 of 72 | 33 of 285 |
| **Boosted trees** | **0.985** | **0.936** | 0.910 to 0.960 | 56 of 72 | 28 of 285 |
| Boosted trees and sky latitude | 0.989 | 0.933 | 0.906 to 0.960 | 55 of 72 | 30 of 285 |

What this shows:

- Every method looks better in the usual cross-check than it does on the sources people wanted named. For boosted trees, balanced accuracy falls from 0.957 to 0.840.
- One reason is brightness. Known sources have a median detection strength of 9.5 sigma, the later ones 6.0 sigma, so their measurements are noisier.
- Variability helps on known sources (0.928 to 0.970) but not on the later ones (0.853 to 0.845). Faint galaxies do not show clear variability.
- Sky latitude helps in the cross-check and not in the real test, so the main model leaves it out.

## Today's unknown sources

A second model learns from everything named by 2023 and ranks the 2,563 sources that still have no name. 311 score above 0.9 as pulsar candidates, 132 of them with no analysis warning in the catalogue. The list is in `results/unknown_sources_2023.csv`. These are suggestions for follow-up, not discoveries, and the score is a ranking rather than a probability.

## Data

Fermi Large Area Telescope source catalogues from the [NASA Fermi Science Support Center](https://fermi.gsfc.nasa.gov/ssc/data/access/lat/):

- 3FGL, published in 2015, from 4 years of data
- 4FGL-DR4, released in 2023, from 14 years of data

A 2015 source and a 2023 source count as the same one when their 95% error circles touch and they are less than 0.5 degrees apart.

## Run it

```
pip install -r requirements.txt
pytest
python gamma.py
```

It downloads about 12 MB, runs on a CPU and takes about 2 minutes.

## Limits

- Only sources that someone managed to identify can be scored. 325 were still unknown in 2023 and 306 had no match in the new catalogue, and those may be the harder cases.
- Some later identifications were helped by the same clues the model uses, for example a curved spectrum leading to a radio search for a pulsar. That can flatter every method.
- The model knows two answers, galaxy or pulsar. 22 of the sources turned out to be something else, mostly binary stars and supernova remnants.
