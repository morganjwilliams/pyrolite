import matplotlib.axes
import numpy as np

from ...util.classification import Herron as Herronclassifier
from ...util.classification import Pettijohn as PJclassifier
from ...util.log import Handle
from ...util.plot.axes import init_axes

logger = Handle(__name__)


def Pettijohn(
    ax: matplotlib.axes.Axes | None = None,
    add_labels: bool = False,
    which_labels: str = "ID",
    relim: bool = True,
    color: str = "k",
    **kwargs,
) -> matplotlib.axes.Axes:
    """
    Adds the Pettijohn (1973) sandstones classification diagram.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to add the template on to.
    add_labels : bool
        Whether to add labels at polygon centroids.
    which_labels : str
        Which data to use for field labels - field 'name' or 'ID'.
    relim : bool
        Whether to relimit axes to fit the built in ranges for this diagram.
    color : str
        Line color for the diagram.

    Returns
    -------
    ax : matplotlib.axes.Axes

    References
    -----------
    * Pettijohn, F. J., Potter, P. E. and Siever, R. (1973).
      Sand  and Sandstone. New York, Springer-Verlag. 618p.
      doi: `10.1007/978-1-4615-9974-6 <https://dx.doi.org/10.1007/978-1-4615-9974-6>`__

    """
    PJ_xlim, PJ_ylim = (0, 2.5), (-1.5, 1)
    if ax is None:
        xlim, ylim = PJ_xlim, PJ_ylim
    else:
        # if the axes limits are not defaults, update to reflect the axes
        ax_defaults = (0, 1)
        ax_xlim, ax_ylim = ax.get_xlim(), ax.get_ylim()
        xlim, ylim = (
            [ax_xlim, PJ_xlim][np.allclose(ax_xlim, ax_defaults)],
            [ax_ylim, PJ_ylim][np.allclose(ax_ylim, ax_defaults)],
        )
    ax = init_axes(ax=ax, **kwargs)

    pjc = PJclassifier()
    ax = pjc.add_to_axes(
        ax=ax, add_labels=add_labels, which_labels=which_labels, **kwargs
    )
    if relim:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    return ax


def Herron(
    ax: matplotlib.axes.Axes | None = None,
    add_labels: bool = False,
    which_labels: str = "ID",
    relim: bool = True,
    color: str = "k",
    **kwargs,
) -> matplotlib.axes.Axes:
    """
    Adds the Herron (1988) sandstones classification diagram.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to add the template on to.
    add_labels : bool
        Whether to add labels at polygon centroids.
    which_labels : str
        Which data to use for field labels - field 'name' or 'ID'.
    relim : bool
        Whether to relimit axes to fit the built in ranges for this diagram.
    color : str
        Line color for the diagram.

    Returns
    -------
    ax : matplotlib.axes.Axes

    References
    -----------
    * Herron, M.M. (1988). Geochemical classification of terrigenous sands and shales
      from core or log data. Journal of Sedimentary Research, 58(5), pp.820-829.
      doi: `10.1306/212F8E77-2B24-11D7-8648000102C1865D <https://dx.doi.org/10.1306/212F8E77-2B24-11D7-8648000102C1865D>`__

    """
    Herron_xlim, Herron_ylim = (0, 2.5), (-1.5, 2)
    if ax is None:
        xlim, ylim = Herron_xlim, Herron_ylim
    else:
        # if the axes limits are not defaults, update to reflect the axes
        ax_defaults = (0, 1)
        ax_xlim, ax_ylim = ax.get_xlim(), ax.get_ylim()
        xlim, ylim = (
            [ax_xlim, Herron_xlim][np.allclose(ax_xlim, ax_defaults)],
            [ax_ylim, Herron_ylim][np.allclose(ax_ylim, ax_defaults)],
        )
    ax = init_axes(ax=ax, **kwargs)

    hc = Herronclassifier()
    ax = hc.add_to_axes(
        ax=ax, add_labels=add_labels, which_labels=which_labels, **kwargs
    )
    if relim:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    return ax
