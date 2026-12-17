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

"""Both blitz tasks leave the detector-edge cut to measurement."""

import unittest

import numpy as np
from astropy.table import QTable

from lsst.obs.lsst import LsstCam
from lsst.ts.wep.blitz.donutBlitzCorner import DonutBlitzCornerConfig
from lsst.ts.wep.blitz.donutBlitzFam import DonutBlitzFamConfig
from lsst.ts.wep.task.donutSourceSelectorTask import (
    DonutSourceSelectorTask,
    DonutSourceSelectorTaskConfig,
)

# 100 px from R00_SW0's bottom edge, inside the blitz 1.725 deg field cut, and
# within the default selector's 160 px edge margin.
_DET_NAME = "R00_SW0"
_EDGE_XY = (2000.0, 100.0)


def _detection() -> QTable:
    return QTable(
        {
            "donut_id": np.array([1], dtype=np.int64),
            "centroid_x": np.array([_EDGE_XY[0]]),
            "centroid_y": np.array([_EDGE_XY[1]]),
        }
    )


class TestBlitzSelectorEdge(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = LsstCam().getCamera()[_DET_NAME]

    def _selected(self, config: DonutSourceSelectorTaskConfig) -> bool:
        result = DonutSourceSelectorTask(config=config).run(_detection(), self.detector, "")
        return bool(result.selected[0])

    def testDefaultSelectorDropsTheEdgeDonut(self) -> None:
        config = DonutSourceSelectorTaskConfig()
        config.allowFluxless = True
        config.useCustomMagLimit = True
        self.assertFalse(self._selected(config))

    def testBlitzSelectorsKeepTheEdgeDonut(self) -> None:
        for name, config in [
            ("corner", DonutBlitzCornerConfig().donutSelector),
            ("fam", DonutBlitzFamConfig().donutSelector),
        ]:
            with self.subTest(mode=name):
                self.assertEqual(config.edgeMargin, 0)
                self.assertTrue(self._selected(config))


if __name__ == "__main__":
    unittest.main()
