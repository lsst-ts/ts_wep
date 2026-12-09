# This file is part of ts_wep.
#
# Developed for the Vera C. Rubin Observatory Telescope and Site Systems.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""The optics-consistency check on a refit WCS, `_wcs_quality_error`."""

from __future__ import annotations

import unittest

import numpy as np

import lsst.geom
from lsst.afw.geom import SkyWcs, makeSkyWcs
from lsst.ts.wep.blitz.cutoutPipeline import _wcs_quality_error

_CENTER = lsst.geom.Point2D(1000.0, 1000.0)
_CRVAL = lsst.geom.SpherePoint(45.0, -30.0, lsst.geom.degrees)

# Mock camera WCS every case here is judged against. Deliberately neither
# exactly 0.2"/px nor exactly isotropic.
_CAMERA_SCALE = 0.2004 / 3600.0
_CAMERA_ANISO = 1.003

# Generous enough that only a deliberate distortion trips them, matching the
# shipped defaults.
_MAX_SCALE_DEV = 0.02
_MAX_ANISO_DEV = 0.03


def _make_wcs(
    scale: float = _CAMERA_SCALE,
    aniso: float = _CAMERA_ANISO,
    rot: float = 0.0,
    shift: float = 0.0,
) -> SkyWcs:
    """A WCS built from its decomposition.

    ``sqrt|det CD|`` is ``scale`` and the singular-value ratio is ``aniso``
    for any ``aniso >= 1``, so the two perturb independently.

    Parameters
    ----------
    scale : float
        Pixel scale in degrees per pixel.
    aniso : float
        Ratio of the CD matrix singular values; 1.0 is perfectly isotropic.
    rot : float
        Rotation of the CD matrix, in degrees.
    shift : float
        Offset of the reference position in declination, in arcseconds.
    """
    root = np.sqrt(aniso)
    theta = np.radians(rot)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return makeSkyWcs(
        crpix=_CENTER,
        crval=_CRVAL.offset(0.0 * lsst.geom.degrees, shift * lsst.geom.arcseconds),
        cdMatrix=rotation @ np.diag([-scale * root, scale / root]),
    )


class TestWcsQualityError(unittest.TestCase):
    """What the check accepts and what it rejects."""

    def _quality_error(self, fitted_wcs: SkyWcs) -> str:
        """`fitted_wcs` judged against the camera WCS at the shipped limits."""
        return _wcs_quality_error(fitted_wcs, _make_wcs(), _CENTER, _MAX_SCALE_DEV, _MAX_ANISO_DEV)

    def testPlausibleRefitPasses(self) -> None:
        """A refit that moved the scale 0.1% and sheared nothing is kept."""
        self.assertEqual(self._quality_error(_make_wcs(scale=_CAMERA_SCALE * 1.001)), "")

    def testScaleBlowUpIsRejected(self) -> None:
        """A 3.3% scale change is rejected, and says so."""
        err = self._quality_error(_make_wcs(scale=_CAMERA_SCALE * 1.033))
        self.assertTrue(err.startswith("scale "), err)

    def testShearIsRejectedAtUnchangedScale(self) -> None:
        """Anisotropy is caught even when the plate scale is untouched."""
        err = self._quality_error(_make_wcs(aniso=_CAMERA_ANISO + 0.177))
        self.assertTrue(err.startswith("aniso "), err)

    def testRotationAndTranslationPass(self) -> None:
        """A pure rotation or a displaced boresight is invisible."""
        self.assertEqual(self._quality_error(_make_wcs(rot=5.0)), "")
        self.assertEqual(self._quality_error(_make_wcs(shift=30.0)), "")


if __name__ == "__main__":
    unittest.main()
