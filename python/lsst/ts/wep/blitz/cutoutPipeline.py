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

"""Per-detector cutout pipeline run in the fork-based worker pool.

All inputs come from `lsst.ts.wep.blitz.utils._COW_STORE`, which the parent
process populates before forking; nothing here imports the subtasks it runs.
"""

__all__ = []

import logging
import time

import numpy as np
from astropy.table import QTable

import lsst.afw.math as afwMath
import lsst.afw.table as afwTable
import lsst.geom
import lsst.meas.base as measBase
from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS, Detector
from lsst.afw.geom import SkyWcs
from lsst.afw.image import Exposure
from lsst.meas.algorithms import ReferenceObjectLoader

from .dataStructures import CutoutResult, DetectorView, SourceSet
from .utils import (
    _ANSI_BOLD,
    _ANSI_YELLOW,
    _COW_STORE,
    _REFCAT_COLUMNS,
    IsrCalibs,
    RefcatLoad,
    _colorize,
    _resolve_donut_radius,
)

_log = logging.getLogger(__name__)

# Factor the `DetectorView` image is binned by.
_VIEW_BINNING = 4


def _wcs_quality_error(
    fitted_wcs: SkyWcs,
    camera_wcs: SkyWcs,
    center: lsst.geom.Point2D,
    max_scale_dev: float,
    max_aniso_dev: float,
) -> str:
    """Check a refit WCS against the optics, returning why it was rejected.

    Good WCS fits invariably reproduce the known pixel scale and pixel
    anisotropy, so use those to check for bad fits.

    Parameters
    ----------
    fitted_wcs : lsst.afw.geom.SkyWcs
        The refit WCS to judge.
    camera_wcs : lsst.afw.geom.SkyWcs
        The detector's WCS before the refit.
    center : lsst.geom.Point2D
        Pixel position to linearize both WCSs at.
    max_scale_dev : float
        Largest fractional pixel-scale change accepted.
    max_aniso_dev : float
        Largest change in anisotropy accepted, where anisotropy is the ratio
        of the CD matrix singular values and 1.0 is perfectly isotropic.

    Returns
    -------
    str
        Why the fit was rejected, or empty if it passed.
    """

    def scale_and_aniso(wcs: SkyWcs) -> tuple[float, float]:
        cd = np.asarray(wcs.getCdMatrix(center))
        sv = np.linalg.svd(cd, compute_uv=False)
        return float(np.sqrt(abs(np.linalg.det(cd)))), float(sv[0] / sv[1])

    scale, aniso = scale_and_aniso(fitted_wcs)
    camera_scale, camera_aniso = scale_and_aniso(camera_wcs)
    d_scale = abs(scale / camera_scale - 1.0)
    d_aniso = abs(aniso - camera_aniso)
    if not np.isfinite(d_scale) or d_scale > max_scale_dev:
        return f"scale changed {d_scale:.2%} from camera WCS (max {max_scale_dev:.2%})"
    if not np.isfinite(d_aniso) or d_aniso > max_aniso_dev:
        return f"aniso changed {d_aniso:.3f} from camera WCS (max {max_aniso_dev:.3f})"
    return ""


def _build_afw_source_cat(detections: QTable, wcs: SkyWcs) -> afwTable.SourceCatalog:
    """Convert a detection QTable into a minimal afwTable.SourceCatalog
    suitable for AstrometryTask.run().

    Parameters
    ----------
    detections : QTable
        Detections with ``centroid_x`` and ``centroid_y`` columns, one row per
        detected donut.
    wcs : lsst.afw.geom.SkyWcs
        The exposure WCS, used to assign each centroid a sky position.

    Returns
    -------
    lsst.afw.table.SourceCatalog
        A contiguous minimal source catalog with one record per detection,
        carrying id, sky coordinates and centroid, ready for
        ``AstrometryTask``.
    """
    schema = afwTable.SourceTable.makeMinimalSchema()
    measBase.SingleFrameMeasurementTask(schema=schema)

    source_cat = afwTable.SourceCatalog(schema)
    centroid_key = afwTable.Point2DKey(schema["slot_Centroid"])
    id_key = schema["id"].asKey()
    ra_key = schema["coord_ra"].asKey()
    dec_key = schema["coord_dec"].asKey()

    # reserve() allocates the records as one block, which is what makes the
    # finished catalog contiguous -- AstrometryTask requires that. Without it,
    # addNew() spills into further blocks past ~100 records and the catalog
    # would need an explicit copy(deep=True) to compact it.
    source_cat.reserve(len(detections))
    for i, row in enumerate(detections):
        x, y = row["centroid_x"], row["centroid_y"]
        sky = wcs.pixelToSky(x, y)
        src = source_cat.addNew()
        src.set(id_key, i)
        src.set(ra_key, sky.getRa())
        src.set(dec_key, sky.getDec())
        src.set(centroid_key, lsst.geom.Point2D(x, y))

    return source_cat


def _source_set(table: QTable | None, mag_column: str) -> SourceSet | None:
    """One stage's centroids as a `SourceSet`, or None if the stage never ran.

    Parameters
    ----------
    table : QTable or None
        A stage's output, carrying ``centroid_x``, ``centroid_y`` and
        ``donut_id``.  None propagates to None: that is what distinguishes a
        stage that did not run from one that ran and selected nothing.
    mag_column : str
        Magnitude column to carry, or ``""`` for a stage that has none (blitz
        detection), which yields all-NaN.  A named column that is absent also
        yields all-NaN rather than raising, since the blitz path NaN-fills the
        refcat columns anyway (see `_REFCAT_COLUMNS`).

    Returns
    -------
    `lsst.ts.wep.blitz.dataStructures.SourceSet` or None
        The stage's centroids, ids and magnitudes, or None when ``table``
        is None.
    """
    if table is None:
        return None
    n = len(table)
    if mag_column and mag_column in table.colnames:
        mag = np.asarray(table[mag_column], dtype=np.float32)
    else:
        mag = np.full(n, np.nan, dtype=np.float32)
    return SourceSet(
        x_det=np.asarray(table["centroid_x"], dtype=float),
        y_det=np.asarray(table["centroid_y"], dtype=float),
        donut_id=np.asarray(table["donut_id"]),
        mag=mag,
    )


def _field_distance_grid(
    detector: Detector, bbox: lsst.geom.Box2I, binning: int, shape: tuple[int, int]
) -> np.ndarray:
    """Field distance [deg] at binned pixel centers, shaped like `shape`.

    Parameters
    ----------
    detector : lsst.afw.cameraGeom.Detector
        The detector whose pixel-to-field-angle transform is evaluated.
    bbox : lsst.geom.Box2I
        The exposure bounding box, supplying the un-binned pixel origin.
    binning : int
        The factor the image was binned by, mapping binned pixel index to
        un-binned position (with a half-pixel center offset).
    shape : tuple of int
        The ``(ny, nx)`` shape of the binned image, and of the returned
        grid.

    Returns
    -------
    numpy.ndarray
        Field distance in degrees at each binned pixel center, shape
        ``shape`` and dtype float32. All-NaN when the transform is
        unavailable.
    """
    try:
        mapping = detector.getTransform(PIXELS, FIELD_ANGLE).getMapping()
        # Binned pixel j covers un-binned [b*j, b*j + b - 1], so its center is
        # at b*j + (b - 1)/2 -- the same half-pixel offset the plot's overlays
        # use.
        offset = (binning - 1) / 2
        ys = np.arange(shape[0]) * binning + offset + bbox.getMinY()
        xs = np.arange(shape[1]) * binning + offset + bbox.getMinX()
        grid_x, grid_y = np.meshgrid(xs, ys)
        field = mapping.applyForward(np.vstack([grid_x.ravel(), grid_y.ravel()]))
        return np.degrees(np.hypot(field[0], field[1])).reshape(shape).astype(np.float32)
    except Exception as exc:  # noqa: BLE001 - decoration only; never fail a cutout
        _log.warning("Field-distance grid unavailable for %s: %s", detector.getName(), exc)
        return np.full(shape, np.nan, dtype=np.float32)


def _detector_view(
    post_isr: Exposure,
    refcat: QTable | None,
    blitz_detections: QTable | None,
    selections: QTable | None,
) -> DetectorView:
    """Bundle one detector's binned pixels and overlay sources for the plot.

    Called at every return of `_cutout_one_exposure` that has an image to
    bundle, including the no-detections one -- a detector that found nothing is
    exactly the one worth looking at.

    The ``.copy()`` matters: without it the array is a view onto the binned
    image's buffer, whose base would be pickled along with it.

    Parameters
    ----------
    post_isr : lsst.afw.image.Exposure
        The background-subtracted post-ISR exposure, binned for the view.
    refcat : QTable or None
        The reference catalog consulted for this detector, or None off the
        refcat path (kept None so an empty overlay does not imply a
        consulted catalog).
    blitz_detections : QTable or None
        The blitz detections for this detector.
    selections : QTable or None
        The sources the donut selector kept.

    Returns
    -------
    `lsst.ts.wep.blitz.dataStructures.DetectorView`
        The binned image, geometry, overlay source sets and per-pixel
        field-distance grid for the focal-plane plot.
    """
    bbox = post_isr.getBBox()
    binned = afwMath.binImage(post_isr.image, _VIEW_BINNING)
    image = binned.getArray().astype(np.float32, copy=True)
    return DetectorView(
        image=image,
        binning=_VIEW_BINNING,
        bbox_min=(bbox.getMinX(), bbox.getMinY()),
        bbox_shape=(bbox.getHeight(), bbox.getWidth()),
        # The refcat is None off the refcat path, and `_source_set` keeps it
        # that way -- an empty overlay would imply a catalog was consulted.
        refcat=_source_set(refcat, "photo_mag"),
        detections=_source_set(blitz_detections, ""),
        selections=_source_set(selections, "photo_mag"),
        field_dist=_field_distance_grid(post_isr.getDetector(), bbox, _VIEW_BINNING, image.shape),
        # Off the live subtask config, not the class default: corner mode
        # overrides maxFieldDist, so the two differ.
        max_field_dist_deg=float(_COW_STORE.select_task.config.maxFieldDist),
    )


def _load_refcat(
    refcat_handles: list,
    exposure: Exposure,
    astrom_ref_filter: str,
    det_name: str,
) -> RefcatLoad | None:
    """Load the reference catalog covering one detector's raw exposure.

    A failed load is a warning and None: that detector falls back to blitz
    detection, as when no shards were supplied.

    Parameters
    ----------
    refcat_handles : list
        Reference-catalog shard handles, possibly empty.
    exposure : lsst.afw.image.Exposure
        The raw (pre-ISR) exposure, whose WCS, bbox and epoch define the box.
    astrom_ref_filter : str
        Reference-catalog filter used for astrometry.
    det_name : str
        Detector name, for the warning.

    Returns
    -------
    `lsst.ts.wep.blitz.utils.RefcatLoad` or None
        The loaded catalog, or None when there are no shards or it failed.
    """
    if not refcat_handles:
        return None
    loader = ReferenceObjectLoader(
        dataIds=[h.dataId for h in refcat_handles],
        refCats=refcat_handles,
    )
    loader.config.pixelMargin = 300  # extra tolerance for uncertain WCS
    try:
        struct = loader.loadPixelBox(
            bbox=exposure.getBBox(),
            wcs=exposure.getWcs(),
            filterName=astrom_ref_filter,
            epoch=exposure.getInfo().getVisitInfo().date.toAstropy(),
        )
    except Exception as exc:
        _log.warning("Failed to load refcat for %s: %s", det_name, exc)
        return None
    return RefcatLoad(refCat=struct.refCat, fluxField=struct.fluxField)


def _cutout_one_exposure(
    raw: Exposure,
    calibs: IsrCalibs,
    refcat_load_result: RefcatLoad | None,
    det_name: str,
    max_fit_scatter: float,
    astrom_ref_filter: str,
    photo_ref_filter: str,
) -> CutoutResult:
    """Run ISR, background subtraction, blitz detection, WCS refit, catalog
    selection, and stamp cutting on one exposure of one detector.

    Takes its per-exposure inputs explicitly so both modes can drive it: corner
    mode has one exposure per detector and reads them from ``_COW_STORE``
    (see `_cutout_corner_detector`), while full-array mode calls this twice per
    detector with the intra and extra exposures of a pair.

    The *subtasks* are still read from the module-level ``_COW_STORE``, which
    the parent populates before forking. That is deliberate: they are identical
    for every call and shared by copy-on-write, so threading them through as
    arguments would buy nothing and cost a pickle.

    Parameters
    ----------
    raw : lsst.afw.image.Exposure
        The raw exposure to process.
    calibs : `lsst.ts.wep.blitz.utils.IsrCalibs`
        This detector's materialized calibrations. Corner mode takes them
        straight from the store; a full-array worker resolves its own handles
        into one of these first.
    refcat_load_result : `lsst.ts.wep.blitz.utils.RefcatLoad` or None
        Pre-loaded reference catalog for this detector, or None to skip the WCS
        refit and refcat-based selection.
    det_name : str
        Detector name, for logging and the returned record.
    max_fit_scatter : float
        Maximum acceptable astrometric scatter, in arcseconds, for the refit
        WCS to be used.
    astrom_ref_filter : str
        Reference catalog flux column prefix used for astrometry.
    photo_ref_filter : str
        Reference catalog flux column prefix used for donut selection.

    Returns
    -------
    `lsst.ts.wep.blitz.dataStructures.CutoutResult`
        This detector's donuts, provenance and per-stage timings.  See that
        class for what each field means.
    """
    # --- ISR ---
    t0 = time.perf_counter()
    isr_task = _COW_STORE.isr_task
    post_isr = isr_task.run(
        raw,
        ptc=calibs.ptc,
        flat=calibs.flat,
        linearizer=calibs.linearizer,
        crosstalk=calibs.crosstalk,
    ).exposure

    # Detector orientation, reported per detector so a consumer can undo the
    # CCS stamp rotation without loading the camera model. Read here because
    # both returns below carry it, including the one that bails out before
    # selection.
    n_quarter = post_isr.getDetector().getOrientation().getNQuarter()

    # --- background subtraction ---
    t1 = time.perf_counter()
    bkg_task = _COW_STORE.bkg_task
    bkg_task.run(exposure=post_isr)

    # --- detect diameter ---
    t2 = time.perf_counter()
    diam_task = _COW_STORE.diam_task
    diam_result = diam_task.run(post_isr)
    donut_diameter = diam_result.diameter
    donut_radius = _resolve_donut_radius(donut_diameter / 2 if donut_diameter is not None else None)

    # --- blitz detection ---
    t3 = time.perf_counter()
    detect_task = _COW_STORE.detect_task
    blitz_detections = detect_task.run(post_isr, donut_radius=donut_radius).detections

    if len(blitz_detections) == 0:
        result = CutoutResult.no_detections(
            det_name=det_name,
            n_quarter=n_quarter,
            isr_run=t1 - t0,
            bkg_run=t2 - t1,
            diam_run=t3 - t2,
            detect_run=time.perf_counter() - t3,
        )
        # Built even here: a detector that detected nothing is the one a reader
        # most wants to see the image of. No selection ran, so only the image
        # and the (empty) detections are meaningful.
        if _COW_STORE.build_detector_view:
            result.view = _detector_view(post_isr, None, blitz_detections, None)
        return result

    # --- astrometry ---
    t4 = time.perf_counter()
    astrom_task = _COW_STORE.astrom_task
    detector = post_isr.getDetector()
    scatter_arcsec = None
    wcs = None
    wcs_err = ""
    if refcat_load_result is None:
        # Skipped explicitly rather than by letting solve() fail on the stub
        # loader: the caller already warned about the missing shards, and both
        # branches below need a refcat anyway.
        wcs_err = "no reference catalog for this detector"
    else:
        # `solve()` replaces the exposure's WCS, so the camera one the refit
        # is judged against has to be held onto first.
        camera_wcs = post_isr.getWcs()
        try:
            astrom_result = astrom_task.solve(
                exposure=post_isr,
                # The diameter task's peaks rather than the blitz detections:
                # the matcher needs a pure source list, and these have already
                # passed its likeness and matched-filter cuts where
                # `BlitzDetectTask` returns every local maximum of its
                # correlation map.
                sourceCat=_build_afw_source_cat(diam_result.detections, camera_wcs),
                load_result=refcat_load_result,
            )
        except Exception as exc:
            wcs_err = f"astrometry solve failed: {type(exc).__name__}: {exc}"
            _log.warning(
                _colorize(
                    "Astrometry solve failed for %s; falling back to blitz detections: %s",
                    _ANSI_BOLD,
                    _ANSI_YELLOW,
                ),
                det_name,
                wcs_err,
            )
        else:
            fitted_wcs = post_isr.getWcs()
            scatter_arcsec = astrom_result.scatterOnSky.asArcseconds()
            if scatter_arcsec >= max_fit_scatter:
                wcs_err = f'scatter {scatter_arcsec:.2f}" >= {max_fit_scatter}"'
            else:
                wcs_err = _wcs_quality_error(
                    fitted_wcs,
                    camera_wcs,
                    detector.getBBox().getCenter(),
                    _COW_STORE.max_wcs_scale_dev,
                    _COW_STORE.max_wcs_aniso_dev,
                )
            if not wcs_err:
                wcs = fitted_wcs
            else:
                _log.warning(
                    _colorize(
                        "Rejected the WCS refit for %s; falling back to blitz detections: %s",
                        _ANSI_BOLD,
                        _ANSI_YELLOW,
                    ),
                    det_name,
                    wcs_err,
                )
        # Nothing downstream reads the exposure's WCS today, but leave it the
        # camera one rather than the rejected fit, or the None a failed
        # `solve()` sets.
        if wcs is None:
            post_isr.setWcs(camera_wcs)

    # --- catalog selection ---
    t5 = time.perf_counter()
    selections = blitz_detections
    refcat = None
    cat_err = ""
    selection_source = None
    select_task = _COW_STORE.select_task

    # `wcs` is assigned only on the branch above where the load was not None,
    # so the second test cannot fail here; it is what makes that coupling
    # visible to the reader and to mypy, which tracks the two independently.
    if wcs is not None and refcat_load_result is not None:
        try:
            refcat = refcat_load_result.refCat.copy(deep=True)
            afwTable.updateRefCentroids(wcs, refcat)
            # Much quicker to just copy the keys we need than convert the whole
            # table to astropy
            keys = [
                "id",
                "coord_ra",
                "coord_dec",
                "centroid_x",
                "centroid_y",
                f"{photo_ref_filter}_flux",
                f"{astrom_ref_filter}_flux",
            ]
            refcat = QTable({k: np.array(refcat[k]) for k in keys})
            # The refcat source id is the donut id from here on: it is what
            # `Donut.donut_id` and the catalog's `donut_id` column carry on the
            # refcat path (blitz detection supplies its own 1..N counter under
            # the same name).
            refcat.rename_column("id", "donut_id")
            refcat["photo_flux"] = refcat[f"{photo_ref_filter}_flux"]
            refcat["astrom_flux"] = refcat[f"{astrom_ref_filter}_flux"]
            with np.errstate(invalid="ignore", divide="ignore"):
                refcat["photo_mag"] = -2.5 * np.log10(refcat["photo_flux"]) + 31.4
                refcat["astrom_mag"] = -2.5 * np.log10(refcat["astrom_flux"]) + 31.4
            # `sourceCat` stays camelCase: it is `DonutSourceSelectorTask`'s
            # own Struct field, not a blitz name to convert.
            selections = select_task.run(refcat, detector, photo_ref_filter).sourceCat
            selection_source = "refcat"
        except Exception as exc:
            cat_err = str(exc)
            refcat = None  # don't leave a partially-built refcat around

    # If the refcat path didn't produce a selection, run the blitz detections
    # through the same selector.  If that also fails, then exit gracefully.
    if selection_source != "refcat":
        # Every table reaching `CutDonutStampsTask` carries the
        # refcat-provenance columns, so that a blitz-path donut is a row with
        # NaN values rather than a row the consumer has to test the schema for.
        # Both branches below derive `selections` from `blitz_detections` --
        # the selector returns a row subset, and the failure branch an empty
        # slice -- so filling them here covers both.  Mutating in place is
        # safe: `blitz_detections` is built fresh per detector, and this path
        # is the only one that reads it again.
        for column in _REFCAT_COLUMNS:
            blitz_detections[column] = np.full(len(blitz_detections), np.nan)
        try:
            selections = select_task.run(blitz_detections, detector, "").sourceCat
            selection_source = "blitz_selected"
        except Exception as exc:
            cat_err = cat_err or str(exc)
            _log.warning(
                "Donut selector failed on blitz detections for %s; dropping detector's donuts: %s",
                det_name,
                exc,
            )
            selections = blitz_detections[:0]  # empty; flows through to empty catalog
            selection_source = "blitz_failed"
    _log.info("Donut selection path: %s (%d sources)", selection_source, len(selections))

    # --- stamp cutting ---
    t6 = time.perf_counter()
    measure_task = _COW_STORE.measure_task
    candidates = measure_task.run(
        post_isr,
        selections,
        donut_radius=donut_radius,
    ).measurements
    cut_task = _COW_STORE.cut_task
    cut_result = cut_task.run(post_isr, candidates, refcat, donut_radius=donut_radius)

    t7 = time.perf_counter()

    return CutoutResult(
        det_name=det_name,
        catalog=cut_result.donuts,
        rejected_catalog=cut_result.rejected_donuts,
        isr_run=t1 - t0,
        bkg_run=t2 - t1,
        diam_run=t3 - t2,
        detect_run=t4 - t3,
        wcs_refit_run=t5 - t4,
        catalog_select_run=t6 - t5,
        stamp_cut_run=t7 - t6,
        scatter_arcsec=scatter_arcsec,
        wcs_refit_error=wcs_err,
        cat_select_error=cat_err,
        selection_source=selection_source,
        n_quarter=n_quarter,
        wcs=wcs,
        # `pair_path` keeps its default; the grouping stage overwrites it.
        # `refcat` is None wherever the refcat path did not produce a
        # selection, which is what makes that overlay absent rather than empty.
        view=(
            _detector_view(post_isr, refcat, blitz_detections, selections)
            if _COW_STORE.build_detector_view
            else None
        ),
    )


def _cutout_corner_detector(args: tuple) -> CutoutResult:
    """Corner-mode entry point: one exposure per detector, from _COW_STORE.

    Takes its arguments as one tuple because that is what `_fork_map` hands a
    work unit, and is a module-level function so it is picklable by name.

    Parameters
    ----------
    args : tuple
        ``(det_name, t_dispatch)``.  Only the detector name crosses the pickle
        boundary; the raw and its calibrations are looked up in ``_COW_STORE``.
        ``t_dispatch`` is the ``time.time()`` timestamp at which the unit was
        dispatched from the parent, used to measure dispatch-to-arrival
        latency.

    Returns
    -------
    `lsst.ts.wep.blitz.dataStructures.CutoutResult`
        As `_cutout_one_exposure`, with the worker timings filled in, or a
        `CutoutResult.dead` if the raw could not be read.
    """
    det_name, t_dispatch = args
    t_arrival = time.time()
    entry = _COW_STORE.corner_detectors[det_name]

    t0 = time.perf_counter()
    try:
        raw = entry.raw_handle.get()
    except Exception as exc:
        reason = f"raw read failed: {type(exc).__name__}: {exc}"
        _log.warning("Cutout worker lost %s: %s", det_name, reason, exc_info=True)
        result = CutoutResult.dead(det_name, reason, selection_source="raw_read_failed")
        result.dispatch_to_arrival = t_arrival - t_dispatch
        return result
    t1 = time.perf_counter()
    refcat_load_result = _load_refcat(
        _COW_STORE.refcat_handles,
        raw,
        _COW_STORE.astrom_ref_filter,
        det_name,
    )
    t2 = time.perf_counter()

    result = _cutout_one_exposure(
        raw=raw,
        calibs=entry.calibs,
        refcat_load_result=refcat_load_result,
        det_name=det_name,
        max_fit_scatter=_COW_STORE.max_fit_scatter,
        astrom_ref_filter=_COW_STORE.astrom_ref_filter,
        photo_ref_filter=_COW_STORE.photo_ref_filter,
    )
    result.dispatch_to_arrival = t_arrival - t_dispatch
    result.raw_read_run = t1 - t0
    result.refcat_run = t2 - t1
    return result
