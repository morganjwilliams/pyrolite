"""
A utility submodule for standardised plot templates to be added to matplotlib axes.

Todo
----
* Make use of new ax.axline features (https://matplotlib.org/3.3.1/users/whats_new.html#new-axes-axline-method)
"""

from ...util.log import Handle
from .AIOCG import AIOCG
from .feldspar import FeldsparTernary
from .jensen import JensenPlot
from .magnetite import Magnetite
from .pearce import pearceThNbYb, pearceTiNbYb
from .QAP import QAP
from .sandstones import Herron, Pettijohn
from .spinel import SpinelFeBivariate, SpinelTrivalentTernary
from .TAS import TAS
from .USDA_soil_texture import USDASoilTexture

logger = Handle(__name__)

__all__ = [
    "AIOCG",
    "QAP",
    "TAS",
    "FeldsparTernary",
    "Herron",
    "JensenPlot",
    "Magnetite",
    "Pettijohn",
    "SpinelFeBivariate",
    "SpinelTrivalentTernary",
    "USDASoilTexture",
    "pearceThNbYb",
    "pearceTiNbYb",
]
