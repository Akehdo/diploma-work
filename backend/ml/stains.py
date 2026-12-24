"""H-DAB stain vectors (Ruifrok & Johnston, 2001) for separating optical density (log10) into stains."""

from __future__ import annotations

import numpy as np

_H = np.array([0.650, 0.704, 0.286])
_DAB = np.array([0.268, 0.570, 0.776])
# Rows: haematoxylin, DAB, and a third vector orthogonal to both; unit length.
STAINS = np.stack([v / np.linalg.norm(v) for v in (_H, _DAB, np.cross(_H, _DAB))])
UNMIX = np.linalg.inv(STAINS)
