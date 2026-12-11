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

"""How `_cutout_one_exposure` hands the diameter task's peaks downstream.

`DonutDetectDiameterTask` is the only detector in the cutout pipeline, so its
table feeds the WCS refit, the fallback selection and the zero-detection exit.
Its id column is ``id`` where the selector path and `Donut.donut_id` read
``donut_id``, and it carries an ``snr`` that means something different from
the stamp SNR `MeasureDonutCandidatesTask` writes -- so what reaches the
selector is pinned here, with every subtask stubbed.
"""

from __future__ import annotations

import math
import unittest
from typing import Any
from unittest import mock

import numpy as np
from astropy.table import QTable

import lsst.pipe.base as pipeBase
from lsst.ts.wep.blitz.cutoutPipeline import _cutout_one_exposure
from lsst.ts.wep.blitz.utils import (
    _COW_STORE,
    _CUTOUT_STAGE_KEYS,
    _REFCAT_COLUMNS,
    CowStore,
    IsrCalibs,
)


def _diameter_table(n: int) -> QTable:
    """A `DonutDetectDiameterTask` detections table with ``n`` peaks."""
    return QTable(
        {
            "id": np.arange(1, n + 1, dtype=np.int64),
            "centroid_x": np.linspace(500.0, 1500.0, n),
            "centroid_y": np.linspace(400.0, 1600.0, n),
            "diameter": np.full(n, 130.0),
            "likeness": np.full(n, 0.9),
            "snr": np.full(n, 40.0),
            "peak_diameter": np.full(n, 128.0),
            "curve_argmax_edge": np.zeros(n, dtype=bool),
        }
    )


class TestCutoutDetections(unittest.TestCase):
    """The detection path, run with no reference catalog so it is taken."""

    def tearDown(self) -> None:
        _COW_STORE.__dict__.clear()

    def _run(self, n_peaks: int) -> tuple[Any, dict[str, mock.MagicMock]]:
        post_isr = mock.MagicMock()
        post_isr.getDetector.return_value.getOrientation.return_value.getNQuarter.return_value = 1
        tasks = {name: mock.MagicMock() for name in ("isr", "bkg", "diam", "select", "measure", "cut")}
        tasks["isr"].run.return_value = pipeBase.Struct(exposure=post_isr)
        tasks["diam"].run.return_value = pipeBase.Struct(detections=_diameter_table(n_peaks), diameter=130.0)
        tasks["select"].run.side_effect = lambda table, detector, ref_filter: pipeBase.Struct(sourceCat=table)
        tasks["measure"].run.side_effect = lambda exposure, selections, donut_radius: pipeBase.Struct(
            measurements=selections
        )
        tasks["cut"].run.return_value = pipeBase.Struct(donuts=[], rejected_donuts=[])
        _COW_STORE.adopt(
            CowStore.for_corner(
                isr_task=tasks["isr"],
                bkg_task=tasks["bkg"],
                diam_task=tasks["diam"],
                astrom_task=mock.MagicMock(),
                select_task=tasks["select"],
                measure_task=tasks["measure"],
                cut_task=tasks["cut"],
                wf_fit_task=mock.MagicMock(),
                wf_estimation_mode="paired",
                max_fit_scatter=1.0,
                astrom_ref_filter="phot_g_mean",
                photo_ref_filter="phot_g_mean",
                max_wcs_scale_dev=0.015,
                max_wcs_aniso_dev=0.05,
                telescope=mock.MagicMock(),
                corner_detectors={},
                det_refcats={},
                build_detector_view=False,
            )
        )
        result = _cutout_one_exposure(
            raw=mock.MagicMock(),
            calibs=IsrCalibs(ptc=None, flat=None, linearizer=None, crosstalk=None),
            refcat_load_result=None,
            det_name="R00_SW0",
            max_fit_scatter=1.0,
            astrom_ref_filter="phot_g_mean",
            photo_ref_filter="phot_g_mean",
        )
        return result, tasks

    def testFallbackSelectsOnTheDiameterTasksPeaks(self) -> None:
        """The selector sees ``donut_id``, the centroids and NaN refcat."""
        result, tasks = self._run(n_peaks=3)

        tasks["diam"].run.assert_called_once()
        tasks["select"].run.assert_called_once()
        table = tasks["select"].run.call_args.args[0]
        self.assertEqual(table.colnames, ["donut_id", "centroid_x", "centroid_y", *_REFCAT_COLUMNS])
        np.testing.assert_array_equal(table["donut_id"], [1, 2, 3])
        for column in _REFCAT_COLUMNS:
            self.assertTrue(np.all(np.isnan(table[column])), column)
        self.assertEqual(result.selection_source, "blitz_selected")
        for key in _CUTOUT_STAGE_KEYS.values():
            self.assertTrue(math.isfinite(getattr(result, key)), key)

    def testNoPeaksIsNoDetections(self) -> None:
        """No peaks exits before the refit, the selector and the cut."""
        result, tasks = self._run(n_peaks=0)

        self.assertEqual(result.selection_source, "no_detections")
        tasks["select"].run.assert_not_called()
        tasks["cut"].run.assert_not_called()
        self.assertTrue(math.isfinite(result.diam_run))
        for key in ("wcs_refit_run", "catalog_select_run", "stamp_cut_run"):
            self.assertTrue(math.isnan(getattr(result, key)), key)


if __name__ == "__main__":
    unittest.main()
