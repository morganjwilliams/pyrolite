"""
These data module provides small toy data sets are from Aitchison (1984). As some of these
compositions were not fully closed, each has been renormalised to 100% over the
parameters "A" to "E".

References
-----------
* Aitchison J. (1984) The statistical analysis of geochemical compositions.
  Journal of the International Association for Mathematical Geology 16, 531-564.
  doi: `10.1007/BF01029316 <https://dx.doi.org/10.1007/BF01029316>`__
"""

import logging

import pandas as pd

from ...comp.codata import renormalise
from ...util.meta import pyrolite_datafolder
from ...util.text import titlecase

logging.getLogger(__name__).addHandler(logging.NullHandler())
logger = logging.getLogger(__name__)

__folder__ = pyrolite_datafolder(subfolder="Aitchison")


def _load_frame(filename: str) -> pd.DataFrame:
    path = __folder__ / filename
    df = pd.read_csv(path)
    df.loc[:, ["A", "B", "C", "D", "E"]] = renormalise(
        df.loc[:, ["A", "B", "C", "D", "E"]]
    )  # some of these are not closed to 100%
    df = df.set_index("Specimen")
    df.attrs["name"] = titlecase(path.stem)
    return df


def load_boxite():
    return _load_frame("boxite.csv")


def load_coxite():
    return _load_frame("coxite.csv")


def load_hongite():
    return _load_frame("hongite.csv")


def load_kongite():
    return _load_frame("kongite.csv")
