"""
A utility submodule for standardised plot templates to be added to matplotlib axes.

Todo
----
* Make use of new ax.axline features (https://matplotlib.org/3.3.1/users/whats_new.html#new-axes-axline-method)
"""

from ...util.log import Handle
from .feldspar import FeldsparTernary
from .jensen import JensenPlot
from .pearce import pearceThNbYb, pearceTiNbYb
from .QAP import QAP
from .sandstones import Herron, Pettijohn
from .spinel import SpinelFeBivariate, SpinelTrivalentTernary
from .TAS import TAS
from .USDA_soil_texture import USDASoilTexture
from .AIOCG import AIOCG
from .magnetite import Magnetite

logger = Handle(__name__)

__all__ = [
    "QAP",
    "TAS",
    "FeldsparTernary",
    "Herron",
    "JensenPlot",
    "Pettijohn",
    "SpinelFeBivariate",
    "SpinelTrivalentTernary",
    "USDASoilTexture",
    "pearceThNbYb",
    "pearceTiNbYb",
    "AIOCG"
    "Magnetite",
]
