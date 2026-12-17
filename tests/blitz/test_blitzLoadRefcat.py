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

"""What the workers ask `_load_refcat` to load, with the loader patched out."""

from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

from lsst.ts.wep.blitz import cutoutPipeline, famPipeline
from lsst.ts.wep.blitz.utils import RefcatLoad


class _Handle:
    """A deferred handle returning ``obj``, or raising ``exc``."""

    def __init__(self, obj: Any = None, exc: Exception | None = None) -> None:
        self.obj = obj
        self.exc = exc

    def get(self, component: str | None = None, **kwargs: Any) -> Any:
        if self.exc is not None:
            raise self.exc
        return self.obj


def _exposure() -> SimpleNamespace:
    """An exposure stand-in exposing exactly what the refcat box needs."""
    visit_info = SimpleNamespace(date=SimpleNamespace(toAstropy=lambda: "epoch"))
    return SimpleNamespace(
        getBBox=lambda: "bbox",
        getWcs=lambda: "wcs",
        getInfo=lambda: SimpleNamespace(getVisitInfo=lambda: visit_info),
    )


class TestLoadRefcat(unittest.TestCase):
    """`_load_refcat`, shared by both modes' workers."""

    def test_loads_the_raw_box_with_margin(self) -> None:
        shards = [SimpleNamespace(dataId="htm7-a"), SimpleNamespace(dataId="htm7-b")]
        with mock.patch.object(cutoutPipeline, "ReferenceObjectLoader") as loader_class:
            loader = loader_class.return_value
            loader.loadPixelBox.return_value = SimpleNamespace(refCat="cat", fluxField="flux")
            load = cutoutPipeline._load_refcat(shards, _exposure(), "phot_g_mean", "R00_SW0")

        self.assertEqual(load, RefcatLoad(refCat="cat", fluxField="flux"))
        loader_class.assert_called_once_with(dataIds=["htm7-a", "htm7-b"], refCats=shards)
        self.assertEqual(loader.config.pixelMargin, 300)
        loader.loadPixelBox.assert_called_once_with(
            bbox="bbox", wcs="wcs", filterName="phot_g_mean", epoch="epoch"
        )


class TestFamWorkerSharesTheRefcatLoad(unittest.TestCase):
    """Full-array mode's worker loads its refcat through the same helper."""

    def test_one_load_against_the_extra_exposure(self) -> None:
        intra_raw, extra_raw = SimpleNamespace(), SimpleNamespace()
        for raw in (intra_raw, extra_raw):
            raw.getDetector = lambda: SimpleNamespace(getName=lambda: "R22_S11")
        # Failing the first calibration read stops it after the refcat load.
        stop = _Handle(exc=RuntimeError("stop after the refcat load"))
        entry = SimpleNamespace(
            raws={1: _Handle(intra_raw), 2: _Handle(extra_raw)},
            intrinsic_zernikes=None,
            ptc=stop,
            flat=stop,
            linearizer=stop,
            crosstalk=stop,
        )
        store = SimpleNamespace(
            fam_detectors={94: entry},
            wf_estimation_mode="paired",
            pair_match_tolerance=0.5,
            offsets_by_exposure={},
            intra_exposure=1,
            extra_exposure=2,
            refcat_handles=["shard"],
            astrom_ref_filter="phot_g_mean",
        )
        load_refcat = mock.Mock(return_value=None)
        with (
            mock.patch.object(famPipeline, "_COW_STORE", store),
            mock.patch.object(famPipeline, "_load_refcat", load_refcat),
        ):
            out = famPipeline._fam_detector_worker((94, time.time()))

        load_refcat.assert_called_once_with(["shard"], extra_raw, "phot_g_mean", "R22_S11")
        self.assertTrue(math.isfinite(out.refcat_run))
        self.assertIn("stop after the refcat load", out.error)


if __name__ == "__main__":
    unittest.main()
