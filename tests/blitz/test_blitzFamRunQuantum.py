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

"""`DonutBlitzFamTask.runQuantum` hands the workers a real rotator angle."""

from __future__ import annotations

import types
import unittest
import unittest.mock
from typing import Any

import lsst.geom as geom
from lsst.ts.wep.blitz.donutBlitzFam import DonutBlitzFamConfig, DonutBlitzFamTask


class _DataId(dict):
    # No records: runQuantum falls back to the LSSTCam detector numbering.
    records: dict[str, Any] = {}


def _ref(**values: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(dataId=_DataId(values))


class TestRotTelPos(unittest.TestCase):
    def testRotTelPosIsSetWithSpidersOff(self) -> None:
        """Regression: rtp_deg was None unless modelSpiderShadows was on.

        The workers pass it to `getIntrinsicZernikes` as ``rotTelPos``, which
        raises on None whenever the calibration has an OCS term.
        """
        task = DonutBlitzFamTask(config=DonutBlitzFamConfig())  # spiders off
        visit_info = types.SimpleNamespace(
            id=1001,
            boresightParAngle=geom.Angle(40.0, geom.degrees),
            boresightRotAngle=geom.Angle(-20.0, geom.degrees),
            boresightAzAlt=geom.SpherePoint(180.0, 60.0, geom.degrees),
        )
        raw_handle = types.SimpleNamespace(get=lambda component: visit_info)
        butlerQC = unittest.mock.Mock()
        butlerQC.quantum.dataId = {"group": "g", "band": "r", "instrument": "LSSTCam"}
        # A list is the refCat connection: no shards.
        butlerQC.get.side_effect = lambda ref: [] if isinstance(ref, list) else raw_handle
        calib = [_ref(detector=94)]
        inputRefs = types.SimpleNamespace(
            raws=[_ref(exposure=exp, detector=94) for exp in (1000, 1001)],
            refCat=[],
            ptc=calib,
            flat=calib,
            linearizer=calib,
            crosstalk=calib,
            intrinsicZernikes=calib,
        )
        # Stop the quantum at the store, before the fork.
        with unittest.mock.patch.object(task, "_populateCowStore", side_effect=RuntimeError("stop")) as store:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                task.runQuantum(butlerQC, inputRefs, None)

        rtp_deg = store.call_args.kwargs["rtp_deg"]
        self.assertIsNotNone(rtp_deg)
        # rotTelPos = par - rot - 90 = 40 - (-20) - 90.
        self.assertAlmostEqual(rtp_deg, -30.0)


if __name__ == "__main__":
    unittest.main()
