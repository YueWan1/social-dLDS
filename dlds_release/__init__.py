"""Shared helpers for the social-dLDS release.

Install in editable mode from the repository root so every stage script can
import it regardless of where it is run from::

    pip install -e .

Three layers, one module per section of the Methods (analyses import data and methods; figure scripts add
plotting):
    data        where the data are and how the state is built: paths, calms21, keypoints, features, frames, dyadic
    methods     the analyses: operators, action_prediction, nulls, angles, configuration, timecourse, decoding, refits
    plotting    everything that draws (see plotting/__init__.py)
Each subpackage lists its modules.
"""

from .data import paths  # noqa: F401

__version__ = "0.1.0"
