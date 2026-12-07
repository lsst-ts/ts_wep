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

"""Unit tests for `lsst.ts.wep.blitz.wavefrontFitting` helpers."""

from __future__ import annotations

import unittest
from typing import Any

import danish
import numpy as np

from lsst.ts.wep.blitz.dataStructures import _WfGroup
from lsst.ts.wep.blitz.wavefrontFitting import (
    _DANISH_FIELD_RADIUS_RAD,
    _FWHM_BOUNDS,
    WavefrontFittingTask,
    _atm_results,
    _atm_x0_and_bounds,
    _bkg_free_model,
)


class _FakeMultiDonutModel:
    """Stands in for `danish.DZMultiDonutModel`.

    Returns a per-donut stack shaped like the real ``model``: an ``ndarray``
    of shape (nstar, npix, npix) whose slices are distinct, so the caller's
    donut selection is observable.
    """

    def __init__(self, nstar: int, npix: int, nbkg: int) -> None:
        self.nstar = nstar
        self.npix = npix
        self.nbkg = nbkg
        self.stack = np.arange(nstar * npix * npix, dtype=float).reshape(nstar, npix, npix)

    def model(self, **kwargs: Any) -> np.ndarray:
        return self.stack


class TestBkgFreeModel(unittest.TestCase):
    """`_bkg_free_model`, the fitted-background removal helper."""

    def testHigherOrderSelectsSingleDonut(self) -> None:
        """``bkgOrder > 0`` must return just ``donut_idx``'s image.

        Danish's `DZMultiDonutModel.model` returns an ``ndarray`` of shape
        (nstar, npix, npix), not a ``list``, so a ``list`` membership test
        cannot be what picks the donut out of the stack.
        """
        nstar, npix, nbkg = 3, 4, 6
        donut_idx = 1
        danish_model = _FakeMultiDonutModel(nstar, npix, nbkg)
        model_img = np.ones((npix, npix), dtype=float)
        # "fluxes" present marks the multi-donut (is_multi) case.
        fit_params = {
            "fluxes": [10.0, 20.0, 30.0],
            "bkgs": [[1.0] * nbkg] * nstar,
        }

        out = _bkg_free_model(model_img, danish_model, fit_params, donut_idx, bkg_order=1)

        # The one donut's image, not the whole (nstar, npix, npix) stack.
        self.assertEqual(out.shape, (npix, npix))
        np.testing.assert_array_equal(out, danish_model.stack[donut_idx])


class TestAtmMode(unittest.TestCase):
    """`atmMode` selects danish's seeing parameterization end to end."""

    def testFwhmIsTheDefault(self) -> None:
        self.assertEqual(WavefrontFittingTask.ConfigClass().atmMode, "fwhm")

    def testIxxBoundsMatchTheFwhmBounds(self) -> None:
        """The two modes span the same seeing, via danish's conversion."""
        k = danish.DZMultiDonutModel.KOLM_CONST
        x0, bounds = _atm_x0_and_bounds("ixx", k)
        lo, hi = ((k * f) ** 2 for f in _FWHM_BOUNDS)
        self.assertEqual(set(x0), {"Ixx", "Iyy", "Ixy"})
        self.assertEqual(x0["Ixy"], 0.0)
        np.testing.assert_allclose(bounds["Ixx"], [lo, hi])
        np.testing.assert_allclose(bounds["Iyy"], [lo, hi])
        np.testing.assert_allclose(bounds["Ixy"], [-hi, hi])
        x0, bounds = _atm_x0_and_bounds("fwhm", k)
        self.assertEqual(set(x0), {"fwhm"})
        self.assertEqual(bounds["fwhm"], list(_FWHM_BOUNDS))

    def testFwhmAlwaysSetTensorNanInFwhmMode(self) -> None:
        fwhm = _atm_results({"fwhm": 0.8})
        self.assertEqual(fwhm["fwhm"], 0.8)
        for key in ("ixx", "iyy", "ixy"):
            self.assertTrue(np.isnan(fwhm[key]))
        ixx = _atm_results({"Ixx": 0.3, "Iyy": 0.4, "Ixy": 0.05})
        k = danish.DZMultiDonutModel.KOLM_CONST
        self.assertAlmostEqual(ixx["fwhm"], np.sqrt(0.35) / k)
        # A round tensor maps back to the FWHM it was built from.
        round_ = _atm_results({"Ixx": (k * 0.9) ** 2, "Iyy": (k * 0.9) ** 2, "Ixy": 0.0})
        self.assertAlmostEqual(round_["fwhm"], 0.9)
        self.assertEqual((ixx["ixx"], ixx["iyy"], ixx["ixy"]), (0.3, 0.4, 0.05))

    def _fit(self, atm_mode: str, **truth: float) -> Any:
        """Fit two simulated donuts with a real danish model.

        The images are drawn by the same model at ``truth``, so a converged
        fit must recover it.
        """
        config = WavefrontFittingTask.ConfigClass()
        config.atmMode = atm_mode
        config.nollIndices = [4, 5, 6]
        config.logPerGroup = False
        # Noise-free images: tight tolerances so recovery is a real check.
        config.lstsqKwargs.update(xtol=1e-8, ftol=1e-8, gtol=1e-8)
        task = WavefrontFittingTask(config=config)
        group = _WfGroup(donuts=[], group_id="g", band="r", rtp=0.0, alt=None)
        factory = task._build_wf_factory(group)
        z_ref = np.zeros(23)
        z_ref[4] = 2.4e-5
        model = danish.DZMultiDonutModel(
            factory,
            z_refs=[z_ref, -z_ref],
            dz_terms=[(1, j) for j in config.nollIndices],
            field_radius=_DANISH_FIELD_RADIUS_RAD,
            thxs=[0.02, 0.02],
            thys=[0.0, 0.0],
            npix=91,
            bkg_order=config.bkgOrder,
            atm_mode=atm_mode,
        )
        imgs = model.model(
            fluxes=[1e5, 1e5],
            dxs=[0.0, 0.0],
            dys=[0.0, 0.0],
            wavefront_params=[0.0] * 3,
            bkgs=[(0.0,)] * 2,
            **truth,
        )
        imgs = [np.asarray(img) for img in imgs]
        atm_x0, atm_bounds = _atm_x0_and_bounds(atm_mode, model.KOLM_CONST)
        x0 = model.pack_params(
            fluxes=[1e5, 1e5],
            dxs=[0.0, 0.0],
            dys=[0.0, 0.0],
            wavefront_params=[0.0] * 3,
            bkgs=[[0.0]] * 2,
            **atm_x0,
        )
        bounds = model.pack_params(
            fluxes=[[0.0, np.inf]] * 2,
            dxs=[[-60.0, 60.0]] * 2,
            dys=[[-60.0, 60.0]] * 2,
            wavefront_params=[[-np.inf, np.inf]] * 3,
            bkgs=[[[-np.inf, np.inf]]] * 2,
            **atm_bounds,
        )
        bounds = [list(b) for b in zip(*bounds)]
        return task._run_lstsq_fit(model, x0, bounds, imgs, [1.0, 1.0], 60.0, "test")

    def testFwhmModeFillsFwhmOnly(self) -> None:
        result = self._fit("fwhm", fwhm=0.9)
        self.assertEqual(result.outcome, "ok")
        self.assertAlmostEqual(result.fwhm, 0.9, places=3)
        for value in (result.ixx, result.iyy, result.ixy):
            self.assertTrue(np.isnan(value))

    def testIxxModeFillsTheTensorAndEffectiveFwhm(self) -> None:
        result = self._fit("ixx", Ixx=0.40, Iyy=0.30, Ixy=0.05)
        self.assertEqual(result.outcome, "ok")
        k = danish.DZMultiDonutModel.KOLM_CONST
        self.assertAlmostEqual(result.fwhm, np.sqrt(0.35) / k, places=3)
        np.testing.assert_allclose([result.ixx, result.iyy, result.ixy], [0.40, 0.30, 0.05], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
