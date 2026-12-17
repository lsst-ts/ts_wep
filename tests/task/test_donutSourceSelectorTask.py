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

import os
import unittest

import astropy.units as u
import numpy as np
import pandas as pd

from lsst.daf.butler import Butler
from lsst.pex.config import FieldValidationError
from lsst.ts.wep.task.donutSourceSelectorTask import DonutSourceSelectorTask, DonutSourceSelectorTaskConfig
from lsst.ts.wep.utils import getModulePath, readConfigYaml


class TestDonutSourceSelectorTask(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DonutSourceSelectorTaskConfig()
        self.task = DonutSourceSelectorTask()

        moduleDir = getModulePath()
        self.testDataDir = os.path.join(moduleDir, "tests", "testData")
        self.repoDir = os.path.join(self.testDataDir, "gen3TestRepo")

        self.butler = Butler.from_config(self.repoDir)
        self.registry = self.butler.registry
        self.filterName = "g"

        self.magMax = 99.0
        self.magMin = -99.0

    def assertBlendCentersEqual(self, blendCenters: list, expected: list) -> None:
        """Compare a blendCenters result against a list of expected lists.

        The task returns one `numpy.ndarray` per selected source, so the lists
        cannot be compared directly -- ``np.array([]) == []`` is an empty array
        whose truth value is ambiguous.  Convert element-wise first.
        """
        self.assertListEqual([list(centers) for centers in blendCenters], expected)

    def _createTestCat(self) -> tuple[pd.DataFrame, dict]:
        minimalCat = pd.DataFrame()

        # Set magnitudes to test with policy file values
        magPolicyDefaults = readConfigYaml("policy:magLimitStar.yaml")
        defaultFilterKey = f"filter{self.filterName.upper()}"
        self.magMax = magPolicyDefaults[defaultFilterKey]["high"]
        self.magMin = magPolicyDefaults[defaultFilterKey]["low"]
        self.magRange = self.magMax - self.magMin
        magArray = [
            self.magMax - 0.1,
            self.magMax + 1.0,
            self.magMin - 1.0,
            self.magMax - 1.0,
        ]
        flux = (magArray * u.ABmag).to_value(u.nJy)

        minimalCat["g_flux"] = flux
        minimalCat["centroid_x"] = [100.0, 140.0, 190.0, 360.0]
        minimalCat["centroid_y"] = [100.0, 100.0, 100.0, 100.0]
        camera = self.butler.get(
            "camera",
            dataId={"instrument": "LSSTCam"},
            collections=["LSSTCam/calib/unbounded"],
        )
        detector = camera["R22_S11"]
        return minimalCat, detector

    def testValidateConfigs(self) -> None:
        # Check default configuration
        self.OrigTask = DonutSourceSelectorTask(config=self.config, name="Orig Task")
        self.assertEqual(self.OrigTask.config.xCoordField, "centroid_x")
        self.assertEqual(self.OrigTask.config.yCoordField, "centroid_y")
        self.assertFalse(self.OrigTask.config.xCoordField == "center_x")

        # Check configuration changes are passed through
        self.config.xCoordField = "center_x"
        self.ModifiedTask = DonutSourceSelectorTask(config=self.config, name="Mod Task")
        self.assertEqual(self.ModifiedTask.config.xCoordField, "center_x")
        self.assertEqual(self.ModifiedTask.config.yCoordField, "centroid_y")
        self.assertFalse(self.ModifiedTask.config.xCoordField == "centroid_x")

        # Check that error is raised if configuration type is incorrect.
        with self.assertRaises(FieldValidationError):
            # sourceLimit defined to be integer. Float should raise error.
            self.config.sourceLimit = 2.1

    def testSelectSourcesMagLimits(self) -> None:
        minimalCat, detector = self._createTestCat()

        # All donuts should pass since default mag limit is (-99.0, 99.0)
        self.config.useCustomMagLimit = True
        self.config.unblendedSeparation = 30
        # Must come down with unblendedSeparation to stay <= it.  Nothing here
        # is within 30 px of anything else, so no blend arbitration runs and
        # the value itself does not matter.
        self.config.minBlendedSeparation = 0
        self.config.isolatedMagDiff = 2
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, True, True, True])

        # Test magMin
        self.config.magMin = self.magMin
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, True, False, True])

        # Test magMax
        self.config.magMin = -99.0
        self.config.magMax = self.magMax
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, False, True, True])

        # Test Defaults are used when useCustomMagLimit is turned off.
        self.config.useCustomMagLimit = False
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, False, False, True])

    def testSelectSources(self) -> None:
        minimalCat, detector = self._createTestCat()

        # All donuts chosen since none overlap in this instance
        self.config.useCustomMagLimit = True
        self.config.unblendedSeparation = 30
        # Must come down with unblendedSeparation to stay <= it.  Nothing here
        # is within 30 px of anything else, so no blend arbitration runs and
        # the value itself does not matter.
        self.config.minBlendedSeparation = 0
        self.config.isolatedMagDiff = 2
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, True, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]] * 4)
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]] * 4)

        # The first three donuts overlap but none are more than
        # isolatedMagDiff brighter than the rest so none are chosen
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 100
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, False, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]])

        # Will now take the brightest of the three donuts
        # for a total of 2 selected donuts
        self.config.isolatedMagDiff = 0.0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[], []])

        # Test that number of sources in catalog limited by sourceLimit
        # and that the brightest of the allowed donuts is chosen
        # as the only result
        self.config.sourceLimit = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, False])

        # Test that sourceLimit can only be positive integer or -1.  This is
        # enforced by DonutSourceSelectorTaskConfig.validate, which pipe_base
        # runs from Task.__init__, so the raise happens at construction rather
        # than in selectSources.
        self.config.sourceLimit = 0
        with self.assertRaisesRegex(FieldValidationError, "sourceLimit must be a positive integer"):
            DonutSourceSelectorTask(config=self.config, name="Test Task")

        # Test that setting sourceLimit returns all selected sources
        self.config.sourceLimit = -1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])

        # Test that two donuts on either end of the triplet that only
        # blend with one other donut are not accepted if maxBlended
        # is still set to 0.
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 70
        self.config.maxBlended = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, False, True])

        # Test that two donuts on either end of the triplet that only
        # blend with one other donut are accepted even though
        # it does not meet the isolatedMagDiff criterion we allow
        # it because we now allow maxBlended up to 1.
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 70
        self.config.maxBlended = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        # Make sure the one that gets through selection is
        # the brightest one.
        self.assertListEqual(list(testCatSelected), [True, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[140.0], [140.0], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[100.0], [100.0], []])

        # Lower unblendedSeparation so that the first two donuts
        # are the only blended ones. Test that the brighter of the
        # two is accepted and that the blendCentersX and blendCentersY
        # values are consistent with the location of the first accepted
        # donut in the array.
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 41
        self.config.maxBlended = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        # Make sure the first accepted donut is the one with the
        # correct entries in blendCentersX and blendCentersY.
        self.assertListEqual(list(testCatSelected), [True, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[140.0], [], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[100.0], [], []])

        # If we increase unblendedSeparation back to 100 then our group of
        # 3 donuts should all be overlapping and blended. Therefore,
        # maxBlended set to one should not allow the brightest donut
        # through since it is blended with two objects.
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 100
        self.config.maxBlended = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, False, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]])

        # Decrease isolatedMagDiff so that only one of the donuts
        # blended with the brightest donut falls within the range.
        # Even though two fainter donuts fall within the range of
        # unblendedSeparation and 3 donuts are allowed to be blended
        # the returned results of blendCenters should only include
        # the donut that falls within the blended magnitude range.
        # Since the fainter donut should not affect Zernike calculation
        # we don't want to include its footprint in the deblending
        # masks which are created based upon results in blendCenters.
        self.config.isolatedMagDiff = self.magRange + 1.5
        self.config.unblendedSeparation = 100
        self.config.maxBlended = 3
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[100.0], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[100.0], []])

        # If we increase isolatedMagDiff to once again include
        # both sources overlapping the brightest donut as blended
        # then we should have both sources in the blendCenters lists.
        self.config.isolatedMagDiff = self.magRange + 2.5
        self.config.unblendedSeparation = 100
        self.config.maxBlended = 3
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        # Make sure the one that gets through selection is
        # the brightest one.
        self.assertListEqual(list(testCatSelected), [False, False, True, True])
        blendCentersX = testCatStruct.blendCentersX
        blendCentersY = testCatStruct.blendCentersY
        self.assertEqual(len(blendCentersX), 2)
        self.assertEqual(len(blendCentersY), 2)
        # Blend centers come back in ascending magnitude order (the neighbor
        # lists are index-sorted), so x=100 -- the brighter of the two
        # blends -- precedes x=140.
        self.assertBlendCentersEqual(blendCentersX, [[100.0, 140.0], []])
        self.assertBlendCentersEqual(blendCentersY, [[100.0, 100.0], []])

        # Donut furthest from center is over 0.15 degrees from field center
        # and should get cut out when setting maxFieldDist to 0.15
        self.config.unblendedSeparation = 30
        self.config.isolatedMagDiff = 10.0
        self.config.maxFieldDist = 0.15
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, True, True, True])

        # Blended donut separation should exclude all donuts that have a blend
        # less than minBlendedSeparation from themselves even if blends are
        # allowed. First check that it is excluded if closer than the limit.
        self.config.unblendedSeparation = 100
        self.config.minBlendedSeparation = 80
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, False, True])

        # Now test that it is allowed once the minBlendedSeparation is lowered.
        self.config.minBlendedSeparation = 45
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])

        # Test output if we have an empty catalog. Make sure that
        # all parts of the Struct are returned as expected.
        self.config.isolatedMagDiff = 10.0
        self.config.unblendedSeparation = 400
        self.config.maxBlended = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        emptyCat = pd.DataFrame(columns=minimalCat.columns)
        testCatStruct = self.task.selectSources(emptyCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [])
        self.assertEqual(testCatStruct.blendCentersX, None)
        self.assertEqual(testCatStruct.blendCentersY, None)

        # Test that when there are multiple blends but not all are within
        # isolatedMagDiff that the donut centers for only the blended
        # donuts within isolatedMagDiff are kept since these are the only ones
        # that should count as blended.
        self.config.minBlendedSeparation = 55
        self.config.unblendedSeparation = 100
        self.config.isolatedMagDiff = 9.0
        self.config.maxBlended = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[100.0], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[100.0], []])

        # Test same as above but with multiple donuts kept and one donut that
        # should not appear.
        # Need to move donuts away from edge to test with needed separation
        minimalCat["centroid_y"] += 100.0
        minimalCat["centroid_x"] += 100.0
        self.config.unblendedSeparation = 180
        self.config.isolatedMagDiff = 9.0
        self.config.maxBlended = 2
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(minimalCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, False])
        # Ascending magnitude order again: x=460 is brighter than x=200.
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[460.0, 200.0]])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[200.0, 200.0]])

    def testFluxlessRaisesWhenDisabled(self) -> None:
        # A catalog without a flux field must raise when allowFluxless is
        # False (the default), rather than silently selecting on geometry.
        minimalCat, detector = self._createTestCat()
        fluxlessCat = minimalCat.drop(columns=["g_flux"])

        self.config.allowFluxless = False
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        with self.assertRaisesRegex(RuntimeError, "allowFluxless is False"):
            self.task.selectSources(fluxlessCat, detector, self.filterName)

    def testFluxlessSelection(self) -> None:
        # Flux-less catalog: magnitude cuts are skipped, sources are ordered
        # center-out, isolation/blending is decided purely on separation, and
        # no blend centers are produced.  For this detector the field-distance
        # (center-out) order of the four sources is x = 360, 190, 140, 100.
        minimalCat, detector = self._createTestCat()
        fluxlessCat = minimalCat.drop(columns=["g_flux"])

        self.config.allowFluxless = True
        self.config.minBlendedSeparation = 0

        # Nothing within 30 px of anything else -> all four kept, no blends,
        # even though no flux is present to apply magnitude cuts.
        self.config.unblendedSeparation = 30
        self.config.maxBlended = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [True, True, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]] * 4)
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]] * 4)

        # Widen the radius so the first three donuts overlap.  With maxBlended
        # 0 (full isolation required) only the isolated far donut survives; the
        # three members of the cluster are all rejected.
        self.config.unblendedSeparation = 100
        self.config.maxBlended = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [False, False, False, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]])

        # unblendedSeparation 70 leaves only adjacent pairs {100,140},
        # {140,190} overlapping.  maxBlended 1 lets a one-neighbor donut
        # through, and the more central member of each overlap wins: x=190
        # (more central than x=140) and the isolated x=360 are kept.
        self.config.unblendedSeparation = 70
        self.config.maxBlended = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [False, False, True, True])

        # minBlendedSeparation rejects a candidate outright when a neighbor is
        # closer than it, regardless of maxBlended.  x=190's nearest neighbor
        # (x=140) is 50 px away: a floor of 45 allows it, 55 rejects it.
        self.config.unblendedSeparation = 100
        self.config.maxBlended = 5
        self.config.minBlendedSeparation = 45
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [False, False, True, True])

        self.config.minBlendedSeparation = 55
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [False, False, False, True])

        # sourceLimit keeps the most central survivors first: with everything
        # isolated and a limit of 1, the single kept source is the most
        # central one (x=360), not the first in catalog order.
        self.config.unblendedSeparation = 30
        self.config.minBlendedSeparation = 0
        self.config.maxBlended = 0
        self.config.sourceLimit = 1
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.selectSources(fluxlessCat, detector, self.filterName)
        self.assertListEqual(list(testCatStruct.selected), [False, False, False, True])

    def testFluxlessRunIgnoresFilterName(self) -> None:
        # The flux-less path never consults the filter, so run() succeeds even
        # with a filter that has no flux field or policy entry, returning the
        # empty-array blend centers of the geometry-only mode.
        minimalCat, detector = self._createTestCat()
        fluxlessCat = minimalCat.drop(columns=["g_flux"])

        self.config.allowFluxless = True
        self.config.unblendedSeparation = 30
        self.config.minBlendedSeparation = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.run(fluxlessCat, detector, "nonexistentFilter")
        self.assertListEqual(list(testCatStruct.selected), [True, True, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]] * 4)
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]] * 4)

    def testEdgeMargin(self) -> None:
        # Three isolated sources: 50 px from the left edge, 50 px from the
        # bottom edge, and mid-detector.
        _, detector = self._createTestCat()
        edgeCat = pd.DataFrame({"centroid_x": [50.0, 2000.0, 2000.0], "centroid_y": [2000.0, 50.0, 2000.0]})
        self.config.allowFluxless = True

        def selected(cat: pd.DataFrame) -> list[bool]:
            task = DonutSourceSelectorTask(config=self.config, name="Test Task")
            return list(task.selectSources(cat, detector, self.filterName).selected)

        # By default the edge cut is unblendedSeparation, and follows it.
        self.assertIsNone(self.config.edgeMargin)
        self.assertListEqual(selected(edgeCat), [False, False, True])
        self.config.unblendedSeparation = 40
        self.config.minBlendedSeparation = 0
        self.assertListEqual(selected(edgeCat), [True, True, True])

        # An explicit edgeMargin replaces it, independent of the blend radius.
        self.config.unblendedSeparation = 160
        self.config.edgeMargin = 0
        self.assertListEqual(selected(edgeCat), [True, True, True])
        self.config.edgeMargin = 60
        self.assertListEqual(selected(edgeCat), [False, False, True])

        # A source inside the margin is not a candidate but still blends one
        # 90 px away; without it that candidate is kept.
        self.config.edgeMargin = 50
        blendCat = pd.DataFrame({"centroid_x": [10.0, 100.0, 2000.0], "centroid_y": [2000.0] * 3})
        self.assertListEqual(selected(blendCat), [False, False, True])
        self.assertListEqual(selected(blendCat[1:]), [True, True])

        with self.assertRaises(FieldValidationError):
            self.config.edgeMargin = -1

    def testFluxUsedRegardlessOfAllowFluxless(self) -> None:
        # When flux is present it is always used, so allowFluxless must not
        # change the result: the flux-driven selection and blend centers are
        # identical whether the flag is True or False.
        minimalCat, detector = self._createTestCat()

        self.config.useCustomMagLimit = True
        self.config.unblendedSeparation = 100
        self.config.minBlendedSeparation = 0
        self.config.isolatedMagDiff = 0.0

        results = {}
        for allowFluxless in (False, True):
            self.config.allowFluxless = allowFluxless
            task = DonutSourceSelectorTask(config=self.config, name="Test Task")
            struct = task.selectSources(minimalCat, detector, self.filterName)
            results[allowFluxless] = (
                list(struct.selected),
                [list(centers) for centers in struct.blendCentersX],
            )
        self.assertEqual(results[True], results[False])
        # Sanity check: the flux path really ran (brightest-of-cluster kept).
        self.assertListEqual(results[True][0], [False, False, True, True])

    def testTaskRun(self) -> None:
        minimalCat, detector = self._createTestCat()

        # All donuts should pass since default mag limit is (-99.0, 99.0)
        self.config.useCustomMagLimit = True
        self.config.unblendedSeparation = 30
        # Must come down with unblendedSeparation to stay <= it.  Nothing here
        # is within 30 px of anything else, so no blend arbitration runs and
        # the value itself does not matter.
        self.config.minBlendedSeparation = 0
        self.config.isolatedMagDiff = 2
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.run(minimalCat, detector, self.filterName)
        np.testing.assert_array_equal(testCatStruct.sourceCat, minimalCat)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [True, True, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[]] * 4)
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[]] * 4)

        # Will now take the brightest of the three donuts that overlap
        # for a total of 2 selected donuts
        self.config.unblendedSeparation = 100
        self.config.isolatedMagDiff = 0.0
        self.config.minBlendedSeparation = 0
        self.task = DonutSourceSelectorTask(config=self.config, name="Test Task")
        testCatStruct = self.task.run(minimalCat, detector, self.filterName)
        np.testing.assert_array_equal(testCatStruct.sourceCat, minimalCat.iloc[2:])
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [False, False, True, True])
        self.assertBlendCentersEqual(testCatStruct.blendCentersX, [[], []])
        self.assertBlendCentersEqual(testCatStruct.blendCentersY, [[], []])

        # Test output if we have an empty catalog. Make sure that
        # all parts of the Struct are returned as expected.
        emptyCat = pd.DataFrame(columns=minimalCat.columns)
        testCatStruct = self.task.run(emptyCat, detector, self.filterName)
        testCatSelected = testCatStruct.selected
        self.assertListEqual(list(testCatSelected), [])
        self.assertEqual(testCatStruct.blendCentersX, None)
        self.assertEqual(testCatStruct.blendCentersY, None)
