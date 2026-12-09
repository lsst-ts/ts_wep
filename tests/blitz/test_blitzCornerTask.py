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

"""`DonutBlitzCornerTask` helpers that do not need the full pipeline.

These exercise methods of the corner task in isolation -- calling them unbound
against a lightweight stand-in -- so they stay cheap enough to run without
standing up every ISR and fitting subtask.
"""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from lsst.ts.wep.blitz.catalogBuilder import _build_donut_catalog
from lsst.ts.wep.blitz.dataStructures import Donut
from lsst.ts.wep.blitz.donutBlitzCorner import (
    _OUTPUT_STAGE_KEYS,
    _SINK_OUTPUTS,
    DonutBlitzCornerConfig,
    DonutBlitzCornerConnections,
    DonutBlitzCornerTask,
)
from lsst.ts.wep.blitz.donutBlitzPlot import _PLOT_OUTPUT_NAMES
from lsst.ts.wep.blitz.utils import _ZK_JMAX


def _minimalDonut(**overrides: Any) -> Donut:
    """A Donut carrying just enough for `_annotateDonuts` to read it."""
    kwargs: dict[str, Any] = dict(
        det_name="R00_SW0",
        stamp=np.ones((167, 167), dtype=float),
        thx_ccs=0.0,
        thy_ccs=0.0,
        flux=1.0,
        band="r",
        det_id=191,
        visit_id=1,
        x_det=0.0,
        y_det=0.0,
        donut_id=1,
        inner_frac=0.0,
        outer_frac=0.0,
        outer_asym=0.0,
        donut_radius=60.0,
        snr=100.0,
        bkg=0.0,
        bkg_std=1.0,
        n_quarter=0,
        photo_mag=float("nan"),
        astrom_mag=float("nan"),
        nearby_photo=[],
        nearby_astrom=[],
    )
    kwargs.update(overrides)
    return Donut(**kwargs)


class _RecordingCalib:
    """Stand-in `lsst.ip.isr.IntrinsicZernikes` recording its query points.

    `_annotateDonuts` reads the calibration only through
    `getIntrinsicZernikes`, so a recorder is enough to pin which field point
    and rotator angle the donut's intrinsics were evaluated at.  The signature
    mirrors the real calib exactly -- positional ``field_x``/``field_y`` in
    degrees, ``rotTelPos`` in degrees, and snake_case ``noll_indices`` -- so a
    call passing the wrong keyword fails here the way it would in production.
    """

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def getIntrinsicZernikes(
        self,
        field_x: float,
        field_y: float,
        rotTelPos: float = 0.0,
        noll_indices: Any = None,
    ) -> np.ndarray:
        self.calls.append(
            SimpleNamespace(
                field_x=field_x,
                field_y=field_y,
                rotTelPos=rotTelPos,
                noll_indices=noll_indices,
            )
        )
        return np.full((1, len(noll_indices)), 7.0)


class _FieldDependentNanCalib:
    """Intrinsics that extrapolate to NaN only off one side of the field.

    A real field-angle extrapolation failure strikes some field points and not
    others.  Here any donut at negative ``field_x`` comes back with NaN past
    the first four terms; the rest stay finite, so one detector can carry both
    a healthy and a poisoned donut.
    """

    def getIntrinsicZernikes(
        self,
        field_x: float,
        field_y: float,
        rotTelPos: float = 0.0,
        noll_indices: Any = None,
    ) -> np.ndarray:
        zk = np.full((1, len(noll_indices)), 7.0)
        if field_x < 0.0:
            zk[0, 4:] = np.nan
        return zk


class TestAnnotateDonutsIntrinsics(unittest.TestCase):
    """`_annotateDonuts` evaluates intrinsics at the rotated field point.

    The intrinsic Zernikes depend on the rotator angle, so a donut's field
    angle alone is not enough -- the rotTelPos has to be threaded through to
    `getIntrinsicZernikes`.  These pin that it is, for selected and rejected
    donuts alike, and that a detector with no calibration is left with no
    intrinsics rather than raising.
    """

    def _annotate(self, results: list[Any], rtp_deg: float, calib_by_name: dict) -> None:
        # `_annotateDonuts` never touches `self`, so an unbound call with a
        # dummy avoids standing up the whole task and its subtasks.
        DonutBlitzCornerTask._annotateDonuts(object(), results, rtp_deg, calib_by_name)

    def test_intrinsics_evaluated_at_the_rotated_field_point(self) -> None:
        rtp_deg = 23.0
        calib = _RecordingCalib()
        # Off axis in both axes, so a dropped or swapped angle would show.
        selected = _minimalDonut(thx_ccs=0.018, thy_ccs=0.009)
        rejected = _minimalDonut(donut_id=2, thx_ccs=-0.01, thy_ccs=0.02)
        results = [SimpleNamespace(det_name="R00_SW0", catalog=[selected], rejected_catalog=[rejected])]

        self._annotate(results, rtp_deg, {"R00_SW0": calib})

        # Both the selected and the rejected donut are evaluated.
        self.assertEqual(len(calib.calls), 2)
        for donut, call in zip((selected, rejected), calib.calls):
            self.assertAlmostEqual(call.rotTelPos, rtp_deg)
            self.assertAlmostEqual(call.field_x, np.degrees(donut.thx_ccs))
            self.assertAlmostEqual(call.field_y, np.degrees(donut.thy_ccs))
            np.testing.assert_array_equal(call.noll_indices, np.arange(4, _ZK_JMAX + 1))
            # The squeezed result lands on the donut.
            self.assertEqual(donut.intrinsic_zk.shape, (_ZK_JMAX + 1 - 4,))

    def test_no_calibration_leaves_intrinsics_unset(self) -> None:
        """A detector with no calib gets None intrinsics, not a crash."""
        donut = _minimalDonut()
        results = [SimpleNamespace(det_name="R00_SW0", catalog=[donut], rejected_catalog=[])]

        self._annotate(results, 23.0, {})

        self.assertIsNone(donut.intrinsic_zk)


class TestAnnotateDonutsRejectsNanIntrinsics(unittest.TestCase):
    """`_annotateDonuts` keeps NaN-intrinsics donuts out of the fit.

    Field-angle extrapolation can return intrinsics that are finite for the
    first terms and NaN beyond.  Such a donut must leave the accepted catalog
    -- otherwise its NaN rides into the joint model's reference wavefront and
    the fit returns at its initial guess (``fwhm=1.0``, zero deviation) while
    still reporting success -- but it must stay cataloged as a rejected row.
    """

    def _annotate(self, results: list[Any], rtp_deg: float, calib_by_name: dict) -> None:
        DonutBlitzCornerTask._annotateDonuts(object(), results, rtp_deg, calib_by_name)

    def test_nan_intrinsics_donut_moves_to_rejected(self) -> None:
        # `good` is at positive field_x (finite intrinsics); `bad` at negative
        # field_x (NaN tail), per `_FieldDependentNanCalib`.
        good = _minimalDonut(donut_id=1, thx_ccs=0.018, thy_ccs=0.009)
        bad = _minimalDonut(donut_id=2, thx_ccs=-0.01, thy_ccs=0.02)
        result = SimpleNamespace(det_name="R00_SW0", catalog=[good, bad], rejected_catalog=[])

        self._annotate([result], 23.0, {"R00_SW0": _FieldDependentNanCalib()})

        # `bad` left the accepted catalog and is flagged; `good` stayed clean.
        # Identity checks: a dataclass `==` over the donuts' array fields is
        # ambiguous.
        self.assertEqual(len(result.catalog), 1)
        self.assertIs(result.catalog[0], good)
        self.assertEqual(len(result.rejected_catalog), 1)
        self.assertIs(result.rejected_catalog[0], bad)
        self.assertTrue(bad.rejected_nan_intrinsics)
        self.assertTrue(bad.rejected)
        self.assertFalse(good.rejected_nan_intrinsics)


class _FakeQC:
    """Put-only `QuantumContext` stand-in, recording writes in put order."""

    def __init__(self) -> None:
        self.puts: list[tuple[str, Any]] = []

    def put(self, obj: Any, ref: Any) -> None:
        self.puts.append((ref.datasetType.name, obj))


class _RecordingLog:
    """Logger stand-in capturing the warnings the sink emits."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(msg % args if args else msg)

    def info(self, *args: Any, **kwargs: Any) -> None:
        pass


class _RaisingPlot:
    """Plot subtask stand-in whose writes fail partway through."""

    def putPlots(self, butlerQC: Any, outputRefs: Any, plots: Any) -> None:
        raise RuntimeError("serialization failed")


def _ref(name: str, detector: int | None = None) -> SimpleNamespace:
    """A DatasetRef stand-in with the two fields the sink reads."""
    return SimpleNamespace(datasetType=SimpleNamespace(name=name), dataId={"detector": detector})


class TestOutputSink(unittest.TestCase):
    """The sink `run` writes its outputs through.

    Its whole contract is that writing an output drains the ref, so writing
    again is a no-op.
    `_makeOutputSink` touches `self` only for `.log` and `.plot`, so these
    call it unbound against a stand-in.  A connection the config deleted is
    expressed the way it presents in production: the attribute is simply not
    set on the refs namespace.
    """

    def _sink(self, outputRefs: Any, plot: Any = None) -> Any:
        self.qc = _FakeQC()
        self.log = _RecordingLog()
        stub = SimpleNamespace(log=self.log, plot=plot)
        return DonutBlitzCornerTask._makeOutputSink(stub, self.qc, outputRefs)

    def test_single_ref_output_is_written_and_drained(self) -> None:
        refs = SimpleNamespace(cornerResults=_ref("donutBlitzCornerResults"))
        self._sink(refs)("cornerResults", "TABLE")
        self.assertEqual(self.qc.puts, [("donutBlitzCornerResults", "TABLE")])
        self.assertFalse(hasattr(refs, "cornerResults"))

    def test_second_put_of_a_drained_name_writes_nothing(self) -> None:
        """The guarantee that makes `runQuantum`'s replay safe."""
        refs = SimpleNamespace(cornerResults=_ref("donutBlitzCornerResults"))
        put = self._sink(refs)
        put("cornerResults", "TABLE")
        put("cornerResults", "TABLE")
        self.assertEqual(len(self.qc.puts), 1)

    def test_absent_attribute_is_a_noop(self) -> None:
        refs = SimpleNamespace()
        self._sink(refs)("detectorImages", "TABLE")
        self.assertEqual(self.qc.puts, [])

    def test_none_value_writes_nothing_and_keeps_the_ref(self) -> None:
        """A skipped output must not consume a ref the replay may still use."""
        refs = SimpleNamespace(detectorImages=_ref("donutBlitzCornerDetectorImages"))
        self._sink(refs)("detectorImages", None)
        self.assertEqual(self.qc.puts, [])
        self.assertTrue(hasattr(refs, "detectorImages"))

    def test_zernikes_are_matched_to_refs_by_detector(self) -> None:
        refs = SimpleNamespace(zernikes=[_ref("zernikes", 191), _ref("zernikes", 192)])
        self._sink(refs)("zernikes", {191: "t191", 192: "t192"})
        self.assertEqual(self.qc.puts, [("zernikes", "t191"), ("zernikes", "t192")])
        self.assertFalse(hasattr(refs, "zernikes"))

    def test_zernikes_for_an_unpredicted_detector_warn_rather_than_raise(self) -> None:
        """A corner with no predicted ref is skipped loudly, not fatally."""
        refs = SimpleNamespace(zernikes=[_ref("zernikes", 191)])
        self._sink(refs)("zernikes", {191: "t191", 195: "t195"})
        self.assertEqual(self.qc.puts, [("zernikes", "t191")])
        self.assertEqual(len(self.log.warnings), 1)
        self.assertIn("detector 195", self.log.warnings[0])
        self.assertFalse(hasattr(refs, "zernikes"))

    def test_plot_refs_are_dropped_even_when_putplots_raises(self) -> None:
        """A half-written figure set must not leave a ref to be re-put."""
        refs = SimpleNamespace(
            donutDiagPlot=_ref("donutBlitzCornerDonutPlot"),
            wfDiagPlot=_ref("donutBlitzCornerWfPlot"),
            selectionDiagPlot=_ref("donutBlitzCornerSelectionPlot"),
        )
        put = self._sink(refs, plot=_RaisingPlot())
        with self.assertRaises(RuntimeError):
            put("plots", object())
        for name in _PLOT_OUTPUT_NAMES:
            self.assertFalse(hasattr(refs, name), name)


class TestEmitOutputs(unittest.TestCase):
    """The order the post-fit outputs are written in, and its instrumentation.

    The ordering is the point of `_emitOutputs` existing as its own method:
    the Zernikes feed the AOS closed loop, so they must reach the butler
    before the diagnostic stages run rather than after them.  `run` itself
    cannot be exercised here -- it needs real exposures, ISR and two process
    pools -- but `_emitOutputs` takes only a catalog, and
    `_build_donut_catalog` will build an empty one.
    """

    def _task(self, **flags: bool) -> DonutBlitzCornerTask:
        config = DonutBlitzCornerConfig()
        config.doZernikesOutput = flags.get("zernikes", True)
        config.savePlots = flags.get("plots", True)
        config.doSelectionOutput = flags.get("selection", True)
        return DonutBlitzCornerTask(config=config)

    def _emit(self, task: DonutBlitzCornerTask, put: Any = None) -> Any:
        catalog = _build_donut_catalog([], [], [], [], 7, task._catalogOptions("i"))
        return task._emitOutputs(
            catalog=catalog,
            results=[],
            visit_id=7,
            instrument="LSSTCam",
            mode=task.config.wfEstimationMode,
            visit_info=None,
            t_post0=time.perf_counter(),
            catalog_elapsed=0.5,
            put=put,
        )

    def test_zernikes_and_corner_results_drain_before_the_plot_stage(self) -> None:
        """The ordering guarantee, pinned in full so any reshuffle fails."""
        order: list[str] = []
        self._emit(self._task(), put=lambda name, value: order.append(name))
        self.assertEqual(
            order,
            ["zernikes", "cornerResults", "detectorImages", "selectionOverlays", "plots"],
        )

    def test_stage_times_keys_are_exactly_the_declared_keys_in_order(self) -> None:
        """The per-stage lines and the summary line iterate the same order."""
        result = self._emit(self._task(), put=lambda name, value: None)
        self.assertEqual(tuple(result.stageTimes), _OUTPUT_STAGE_KEYS)

    def test_a_skipped_stage_is_absent_from_stage_times(self) -> None:
        """Absent, not zero: it took no time only by never happening."""
        result = self._emit(self._task(plots=False, selection=False), put=lambda name, value: None)
        for key in ("sel_build", "sel_put", "plot_build", "plot_put"):
            self.assertNotIn(key, result.stageTimes)

    def test_selection_tables_are_not_built_when_nothing_consumes_them(self) -> None:
        emitted: list[str] = []
        result = self._emit(
            self._task(plots=False, selection=False),
            put=lambda name, value: emitted.append(name),
        )
        self.assertIsNone(result.detectorImages)
        self.assertIsNone(result.selectionOverlays)
        self.assertEqual(emitted, ["zernikes", "cornerResults"])

    def test_put_none_returns_every_output_and_writes_nothing(self) -> None:
        """A direct `run` call persists nothing but still builds everything."""
        result = self._emit(self._task())
        self.assertIsNotNone(result.cornerResults)
        self.assertIsInstance(result.zernikes, dict)
        self.assertIsNotNone(result.detectorImages)
        # Without a sink the four write stages legitimately never ran.
        for key in ("zk_put", "cat_put", "sel_put", "plot_put"):
            self.assertNotIn(key, result.stageTimes)

    def test_a_failing_plot_stage_is_swallowed_after_the_outputs_are_written(self) -> None:
        """A broken figure must not cost a visit whose Zernikes are written."""
        task = self._task()
        task.plot = _RaisingPlot()  # type: ignore[assignment]
        emitted: list[str] = []
        with self.assertLogs(task.log.name, level="WARNING") as logs:
            result = self._emit(task, put=lambda name, value: emitted.append(name))
        self.assertIsNone(result.plots)
        self.assertIn("zernikes", emitted)
        self.assertIn("cornerResults", emitted)
        self.assertNotIn("plots", emitted)
        self.assertTrue([m for m in logs.output if "Diagnostic plot stage failed" in m])


class TestSinkAndReplayCompose(unittest.TestCase):
    """`_emitOutputs` draining through the sink, then `runQuantum` replaying.

    This is the composition the whole design rests on, and the one that would
    corrupt a real run if it were wrong: the butler raises
    `ConflictingDefinitionError` on a second write of a dataset, so if the
    replay re-put anything `run` had already written, every quantum would
    fail.  Exercised by reproducing the two halves in order rather than
    through `runQuantum`, which would need stand-ins for all seven input
    dataset types to reach the same code.
    """

    def test_run_then_replay_never_double_puts(self) -> None:
        config = DonutBlitzCornerConfig()
        config.doZernikesOutput = True
        config.savePlots = True
        config.doSelectionOutput = True
        task = DonutBlitzCornerTask(config=config)

        outputRefs = SimpleNamespace(
            cornerResults=_ref("donutBlitzCornerResults"),
            zernikes=[_ref("zernikes", 191)],
            detectorImages=_ref("donutBlitzCornerDetectorImages"),
            selectionOverlays=_ref("donutBlitzCornerSelectionOverlays"),
            donutDiagPlot=_ref("donutBlitzCornerDonutPlot"),
            wfDiagPlot=_ref("donutBlitzCornerWfPlot"),
            selectionDiagPlot=_ref("donutBlitzCornerSelectionPlot"),
        )
        butlerQC = _FakeQC()
        put = task._makeOutputSink(butlerQC, outputRefs)

        catalog = _build_donut_catalog([], [], [], [], 7, task._catalogOptions("i"))
        emitted = task._emitOutputs(
            catalog=catalog,
            results=[],
            visit_id=7,
            instrument="LSSTCam",
            mode=config.wfEstimationMode,
            visit_info=None,
            t_post0=time.perf_counter(),
            put=put,
        )
        during_run = [name for name, _ in butlerQC.puts]

        # What `runQuantum` does once `run` returns.
        for name in _SINK_OUTPUTS:
            put(name, getattr(emitted, name, None))

        after_replay = [name for name, _ in butlerQC.puts]
        self.assertEqual(during_run, after_replay, "the replay wrote something again")
        self.assertEqual(sorted(set(after_replay)), sorted(after_replay), "a dataset was written twice")
        # Every ref drained, so nothing is left for a later sweep to re-put.
        self.assertEqual(vars(outputRefs), {})


class TestSinkOutputsCoverEveryConnection(unittest.TestCase):
    """Every output connection must be reachable through the sink.

    `runQuantum` replays `_SINK_OUTPUTS` and nothing else, so an output
    connection added without a matching name would simply never be written.
    """

    def test_sink_outputs_cover_every_output_connection(self) -> None:
        config = DonutBlitzCornerConfig()
        config.doZernikesOutput = True
        config.savePlots = True
        config.doSelectionOutput = True
        connections = DonutBlitzCornerConnections(config=config)
        # The three figures are written as one sink name, via `putPlots`.
        covered = (set(connections.outputs) - set(_PLOT_OUTPUT_NAMES)) | {"plots"}
        self.assertEqual(covered, set(_SINK_OUTPUTS))


if __name__ == "__main__":
    unittest.main()
