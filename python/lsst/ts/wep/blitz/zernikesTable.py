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

"""The per-corner ``zernikes`` output table, for compatibility with the
non-blitz corner pipeline.

`CalcZernikesTask` emits one ``zernikes`` table per corner, dimensioned
``(visit, detector, instrument)`` and keyed on the extra-focal detector.  This
rebuilds that shape from blitz's per-donut catalog so the same consumers read
blitz output unchanged.

It is a deliberate *subset* of that schema rather than a clone.  Two
families of column are absent:

- The entropy / frac_bad_pix / max_power_grad quality metrics, which blitz
  does not compute.
- The total-OPD ``Z{j}`` and ``Z{j}_intrinsic`` columns.  Intrinsic
  Zernikes are a function of field position, so a joint fit spanning N
  donuts has N *different* intrinsics and no meaningful average; the OPD
  total inherits that.  The deviation is what is actually fit, so it is
  the only Zernike reported.  ``meta["opd_columns"]`` and
  ``meta["intrinsic_columns"]`` are still written, as empty lists, so
  that a consumer configured to read either one trips its own "no
  columns" guard instead of silently averaging nonsense.
"""

from __future__ import annotations

__all__ = ["build_zernikes_tables"]

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.table import QTable

from lsst.ts.wep.task.calcZernikesTask import blurClipZkTable, pos2f_dtype
from lsst.ts.wep.task.combineZernikesBase import CombineZernikesBaseTask
from lsst.utils.logging import LsstLogAdapter

if TYPE_CHECKING:
    from lsst.afw.image import VisitInfo

from .lsstCam import _LSSTCAM
from .utils import (
    CORNER_BY_DET_NAME,
    CORNER_DEFOCAL_BY_DET_NAME,
    CORNER_PAIRS,
    CORNER_WF_MODE_LABEL_PREFIX,
)

# Row-label prefix per `wfEstimationMode`. Shares `utils.CORNER_WF_MODES` with
# the corner task's ChoiceField, so the labels here cannot drift from the
# config's allowed modes and `build_zernikes_tables` can index this directly
# with no fallback. A reader only ever tests `label == "average"`; nothing
# matches on the prefix.
_LABEL_PREFIX = CORNER_WF_MODE_LABEL_PREFIX

# The two sides of focus, as the column-name prefixes the schema uses.
_SIDES = ("intra", "extra")

# The structured (x, y) columns are fed bare arrays rather than
# Quantities: a QTable cannot unit-check a structured dtype, so passing
# one warns ("Units from inserted quantities will be ignored") even
# though the value lands correctly. The unit comes from the column
# definition in `_build_table`, so the values must already be in degrees
# (field) and pixels (centroid). Scalar Quantity columns are different --
# those *are* converted on insert, so the Zernikes below are handed
# `* u.nm` and would be converted if given µm.


def _empty_side_values() -> dict:
    """Column values for a side with no single donut to describe it.

    Used both where a side has no donuts at all (an unpaired row, or a
    one-sided corner) and where it has several (a joint fit), since in neither
    case is there one field position or centroid that the row can honestly
    report.

    Returns
    -------
    `dict`
        Column values for one side of focus, with all-NaN ``field`` and
        ``centroid`` structured entries, NaN ``mag`` and ``sn``, and an
        empty ``donut_id`` string.
    """
    return {
        "field": np.array((np.nan, np.nan), dtype=pos2f_dtype),
        "centroid": np.array((np.nan, np.nan), dtype=pos2f_dtype),
        "mag": np.nan,
        "sn": np.nan,
        "donut_id": "",
    }


@dataclass(frozen=True)
class _CatalogArrays:
    """The catalog columns this module reads, as bare numpy arrays.

    Extracted once per call rather than reached through the table, because
    every astropy table or column access re-wraps values in a Quantity and
    re-reads the column's unit, and this module touches the same dozen
    columns once per fit group.  Units are stripped at extraction, to the
    unit each consumer wanted anyway.

    Attributes
    ----------
    det_name, det_id : numpy.ndarray
        Per-row detector name and id.
    zk_deviation_micron : numpy.ndarray
        Per-row deviation Zernikes, ``(n_rows, n_terms)`` in microns.
    group_fwhm_arcsec, group_fit_success : numpy.ndarray
        Per-row replicated group fit summary.
    thx_deg, thy_deg, x_pix, y_pix, mag, snr, donut_id : numpy.ndarray
        Per-row donut properties the side columns report.
    """

    det_name: np.ndarray
    det_id: np.ndarray
    zk_deviation_micron: np.ndarray
    group_fwhm_arcsec: np.ndarray
    group_fit_success: np.ndarray
    thx_deg: np.ndarray
    thy_deg: np.ndarray
    x_pix: np.ndarray
    y_pix: np.ndarray
    mag: np.ndarray
    snr: np.ndarray
    donut_id: np.ndarray

    @classmethod
    def from_catalog(cls, catalog: QTable) -> _CatalogArrays:
        """Extract the read columns from ``catalog`` in their target units."""

        def value(name: str, unit: u.UnitBase) -> np.ndarray:
            col = catalog[name]
            # Plain columns reach here when the catalog has been round-tripped
            # through a storage class that drops units, so tolerate both.
            return np.asarray(col.to_value(unit) if hasattr(col, "to_value") else col, dtype=float)

        return cls(
            det_name=np.asarray(catalog["det_name"], dtype=str),
            det_id=np.asarray(catalog["det_id"], dtype=int),
            zk_deviation_micron=value("zk_deviation_ccs", u.micron),
            group_fwhm_arcsec=value("group_fwhm", u.arcsec),
            group_fit_success=np.asarray(catalog["group_fit_success"], dtype=bool),
            thx_deg=value("thx_ccs", u.deg),
            thy_deg=value("thy_ccs", u.deg),
            x_pix=value("x_det", u.pix),
            y_pix=value("y_det", u.pix),
            mag=value("photo_mag", u.mag),
            snr=np.asarray(catalog["snr"], dtype=float),
            donut_id=np.asarray(catalog["donut_id"], dtype=str),
        )


def _side_values(arrays: _CatalogArrays, indices: np.ndarray) -> dict:
    """Column values describing one side of focus of one fit group.

    Populated only when the side has exactly one donut; zero or several both
    yield `_empty_side_values`.  See the module docstring: a joint fit has no
    single field point, so reporting one donut's as the row's would imply a
    precision the fit does not have.

    Parameters
    ----------
    arrays : `_CatalogArrays`
        The catalog columns, as extracted once by the caller.
    indices : `numpy.ndarray`
        Catalog row indices for one side of focus of one fit group.

    Returns
    -------
    `dict`
        Column values for the side: ``field`` and ``centroid`` structured
        (x, y) entries, ``mag``, ``sn``, and ``donut_id``.  When ``indices``
        does not name exactly one donut, the result of `_empty_side_values`
        is returned instead.
    """
    if len(indices) != 1:
        return _empty_side_values()

    i = int(indices[0])
    # The schema's field angles are DVCS, which is CCS with x and y swapped
    # (sitcomtn-003); blitz stores CCS. `DonutStamp.calcFieldXY` is the
    # non-blitz source of these and returns DVCS, as confirmed by
    # CalcZernikesTask unpacking it into (ccs_y, ccs_x).
    return {
        "field": np.array((arrays.thy_deg[i], arrays.thx_deg[i]), dtype=pos2f_dtype),
        "centroid": np.array((arrays.x_pix[i], arrays.y_pix[i]), dtype=pos2f_dtype),
        "mag": float(arrays.mag[i]),
        "sn": float(arrays.snr[i]),
        "donut_id": str(arrays.donut_id[i]),
    }


def _build_table(noll_indices: Sequence[int], rows: Sequence[dict]) -> QTable:
    """The output table: the leading average row, then one row per fit group.

    Built from whole column arrays in one construction rather than by
    `astropy.table.Table.add_row` per group, which reallocates every column
    on each call.  The leading all-NaN ``average`` row is required:
    `blurClipZkTable` indexes the per-row fwhm list with ``useIdx - 1`` and
    the fit-failure NaN-out uses ``failIdx + 1``.

    Parameters
    ----------
    noll_indices : sequence of `int`
        The Noll indices that were fitted, one ``Z{j}_deviation`` column
        per index.
    rows : sequence of `dict`
        One dict per fit group, keyed by column name.  Deviation values are
        bare floats in nm; the units are applied here.

    Returns
    -------
    `astropy.table.QTable`
        The assembled table, average row first.
    """
    average = {"label": "average", "used": True}
    for side in _SIDES:
        average.update({f"{side}_{key}": value for key, value in _empty_side_values().items()})
    for col in (f"Z{j}_deviation" for j in noll_indices):
        average[col] = np.nan
    all_rows = [average, *rows]

    table = QTable()
    table["label"] = np.array([r["label"] for r in all_rows], dtype="<U12")
    table["used"] = np.array([r["used"] for r in all_rows], dtype=np.bool_)
    # Structured (x, y) columns are built before the scalars to match the
    # historical column order, and get their units assigned after the fact
    # because QTable does not unit-check structured dtypes.
    for side in _SIDES:
        for key, unit in (("field", u.deg), ("centroid", u.pixel)):
            name = f"{side}_{key}"
            table[name] = np.array([r[name] for r in all_rows], dtype=pos2f_dtype)
            table[name].unit = unit
    for side in _SIDES:
        table[f"{side}_mag"] = np.array([r[f"{side}_mag"] for r in all_rows], dtype="<f4")
        table[f"{side}_sn"] = np.array([r[f"{side}_sn"] for r in all_rows], dtype="<f4")
        table[f"{side}_donut_id"] = np.array([r[f"{side}_donut_id"] for r in all_rows], dtype="<U21")
    for j in noll_indices:
        name = f"Z{j}_deviation"
        table[name] = np.array([r[name] for r in all_rows], dtype="<f4") * u.nm
    return table


def _table_metadata(
    noll_indices: Sequence[int],
    det_names_by_side: dict[str, str | None],
    visit_id: int,
    cam_name: str,
    band: str,
    visit_info: VisitInfo | None,
) -> dict:
    """Metadata for one corner's table, following ``createZkTableMetadata``.

    ``opd_columns`` and ``intrinsic_columns`` are deliberately empty; see the
    module docstring.  All three keys are present regardless, because
    `CombineZernikesSigmaClipTask` selects one of them by config.

    Parameters
    ----------
    noll_indices : sequence of `int`
        The Noll indices that were fitted, written to
        ``meta["noll_indices"]`` and used to name the deviation columns.
    det_names_by_side : `dict` [`str`, `str` or `None`]
        Detector name for each side of focus (``"intra"``/``"extra"``),
        or `None` if that side contributed no donuts.
    visit_id : `int`
        The visit these tables are for.
    cam_name : `str`
        Camera name for ``meta["cam_name"]``.
    band : `str`
        Photometric band for each side's metadata entry.
    visit_info : `lsst.afw.image.VisitInfo` or `None`
        Read for the boresight angles and mjd; omitted when `None`.

    Returns
    -------
    `dict`
        The table metadata, with one entry per side of focus plus the
        ``cam_name``, ``noll_indices``, ``opd_columns``,
        ``intrinsic_columns``, and ``deviation_columns`` keys.
    """
    meta: dict = {}
    dfc_dist = _LSSTCAM.defocal_offset * 1e3
    for side in _SIDES:
        det_name = det_names_by_side[side]
        if det_name is None:
            meta[side] = {}
            continue
        entry = {
            "det_name": det_name,
            "visit": visit_id,
            "dfc_dist": dfc_dist,
            "band": band,
        }
        if visit_info is not None:
            entry["boresight_rot_angle_rad"] = visit_info.boresightRotAngle.asRadians()
            entry["boresight_par_angle_rad"] = visit_info.boresightParAngle.asRadians()
            az_alt = visit_info.boresightAzAlt
            entry["boresight_alt_rad"] = az_alt.getLatitude().asRadians()
            entry["boresight_az_rad"] = az_alt.getLongitude().asRadians()
            ra_dec = visit_info.boresightRaDec
            entry["boresight_ra_rad"] = ra_dec.getLongitude().asRadians()
            entry["boresight_dec_rad"] = ra_dec.getLatitude().asRadians()
            entry["mjd"] = visit_info.date.toAstropy().tai.mjd
        meta[side] = entry

    noll_list = [int(j) for j in noll_indices]
    meta["cam_name"] = cam_name
    meta["noll_indices"] = noll_list
    meta["opd_columns"] = []
    meta["intrinsic_columns"] = []
    meta["deviation_columns"] = [f"Z{j}_deviation" for j in noll_list]
    return meta


def _groups_by_corner(catalog: QTable) -> dict[str, dict[str, np.ndarray]]:
    """Fit groups from the catalog, bucketed by corner.

    One entry per ``group_id``, so a joint fit spanning N donuts appears
    once rather than N times: the catalog replicates every ``group_*``
    value onto each member row, and carrying that through would inflate
    the donut count and hand sigma clipping N identical samples.

    Rows with an empty ``group_id`` are skipped -- no fit consumed them,
    so they have no Zernikes to report.  A group is assigned to the corner
    of its first recognized detector, which is what makes
    ``full_detector`` work: its groups span a single detector rather than
    a corner pair.

    Groups are returned as row *indices* rather than table slices.  Slicing
    an astropy table rebuilds every column and deep-copies each one's unit
    and metadata, which on the per-donut catalog means ~64 columns -- the
    stamp and model images among them -- per group.  Indices leave the
    caller free to touch only the dozen columns it reads.

    Parameters
    ----------
    catalog : `astropy.table.QTable`
        The per-donut catalog.

    Returns
    -------
    `dict` [`str`, `dict` [`str`, `numpy.ndarray`]]
        One entry per corner, each mapping ``group_id`` to the catalog row
        indices for that fit group.  Corners with no groups map to an
        empty dict.
    """
    by_corner: dict[str, dict[str, np.ndarray]] = {corner: {} for corner in CORNER_PAIRS}
    if len(catalog) == 0:
        return by_corner

    group_ids = np.asarray(catalog["group_id"], dtype=str)
    det_names = np.asarray(catalog["det_name"], dtype=str)
    # One pass bucketing row indices by group, preserving first-seen group
    # order and, within a group, catalog row order -- both of which the
    # caller's output row order and "first row answers for the group" rule
    # depend on.
    indices_by_group: dict[str, list[int]] = {}
    for idx, group_id in enumerate(group_ids):
        if not group_id:
            continue
        indices_by_group.setdefault(str(group_id), []).append(idx)

    for group_id, indices in indices_by_group.items():
        corner = None
        for idx in indices:
            corner = CORNER_BY_DET_NAME.get(det_names[idx])
            if corner is not None:
                break
        if corner is None:
            continue
        by_corner[corner][group_id] = np.asarray(indices, dtype=int)
    return by_corner


def _extra_focal_det_id(arrays: _CatalogArrays, indices: np.ndarray) -> int | None:
    """The SW0 (extra-focal) detector id for the corner these rows belong to.

    The corner's two detector ids are always adjacent with SW0 first, so
    either side answers for the pair: an intra-focal row gives it away as
    ``det_id - 1``.  That matters because a corner whose SW0 detector
    contributed no donuts still needs a key to be written under.

    Parameters
    ----------
    arrays : `_CatalogArrays`
        The catalog columns, as extracted once by the caller.
    indices : `numpy.ndarray`
        Catalog row indices for one fit group of a corner.

    Returns
    -------
    `int` or `None`
        The extra-focal (SW0) detector id, or `None` if no recognized
        corner detector is found among the rows.
    """
    for idx in indices:
        side = CORNER_DEFOCAL_BY_DET_NAME.get(arrays.det_name[idx])
        if side == "extra":
            return int(arrays.det_id[idx])
        if side == "intra":
            return int(arrays.det_id[idx]) - 1
    return None


def build_zernikes_tables(
    catalog: QTable,
    noll_indices: Sequence[int],
    wf_mode: str,
    combine_zernikes: CombineZernikesBaseTask,
    visit_id: int,
    cam_name: str = "",
    visit_info: VisitInfo | None = None,
    do_blur_clip: bool = True,
    blur_clip_min_rows: int = 3,
    log: LsstLogAdapter | None = None,
) -> dict[int, QTable]:
    """Build one ``zernikes`` table per corner from the per-donut catalog.

    Parameters
    ----------
    catalog : `astropy.table.QTable`
        The per-donut catalog from
        `lsst.ts.wep.blitz.catalogBuilder._build_donut_catalog`.
    noll_indices : sequence of `int`
        The Noll indices that were fitted, from the fitting subtask's
        config, so the columns cannot drift from the fit.
    wf_mode : `str`
        The ``wfEstimationMode`` the fits ran under.  Selects the row label
        prefix; the row *content* rules do not branch on it.
    combine_zernikes : `CombineZernikesBaseTask`
        The combine subtask, run per corner to fill the average row.
    visit_id : `int`
        The visit these tables are for.
    cam_name : `str`, optional
        Camera name for ``meta["cam_name"]``.
    visit_info : `lsst.afw.image.VisitInfo`, optional
        Read for the boresight angles and mjd in ``meta``.
    do_blur_clip : `bool`, optional
        Sigma clip donuts with outlier blur.
    blur_clip_min_rows : `int`, optional
        Minimum data rows for blur clipping to run.  Below this there is
        nothing to clip against, and running it anyway would replace the
        configured combine's average with an unweighted mean for no gain.
    log : optional
        Logger for the per-corner summary.

    Returns
    -------
    dict [`int`, `astropy.table.QTable`]
        One table per corner that contributed at least one fit, keyed by
        the corner's extra-focal (SW0) detector id.  Corners absent from
        the catalog are omitted entirely rather than written empty.
    """
    noll_indices = [int(j) for j in noll_indices]
    prefix = _LABEL_PREFIX[wf_mode]
    deviation_columns = [f"Z{j}_deviation" for j in noll_indices]
    band = str(catalog["band"][0]) if len(catalog) > 0 else ""

    by_corner = _groups_by_corner(catalog)
    if not any(by_corner.values()):
        return {}
    arrays = _CatalogArrays.from_catalog(catalog)

    tables: dict[int, QTable] = {}
    for corner, groups in by_corner.items():
        if not groups:
            continue

        sw0, sw1 = CORNER_PAIRS[corner]
        det_names_by_side: dict[str, str | None] = {"extra": None, "intra": None}
        det_id = None
        rows: list[dict] = []
        fwhm: list[float] = []
        fit_success: list[bool] = []

        for i, indices in enumerate(groups.values()):
            if det_id is None:
                det_id = _extra_focal_det_id(arrays, indices)

            sides = np.array([CORNER_DEFOCAL_BY_DET_NAME.get(arrays.det_name[idx], "") for idx in indices])
            by_side = {side: indices[sides == side] for side in _SIDES}
            for side in _SIDES:
                if len(by_side[side]) > 0:
                    det_names_by_side[side] = sw1 if side == "intra" else sw0

            row: dict = {"label": f"{prefix}{i + 1}", "used": False}
            for side in _SIDES:
                for key, value in _side_values(arrays, by_side[side]).items():
                    row[f"{side}_{key}"] = value

            # Every member row of a group carries the same replicated fit, so
            # the first answers for all of them.
            zk_deviation = arrays.zk_deviation_micron[indices[0]]
            for j, col in zip(noll_indices, deviation_columns):
                value = zk_deviation[j] if j < len(zk_deviation) else np.nan
                row[col] = value * 1e3
            rows.append(row)

            fwhm.append(float(arrays.group_fwhm_arcsec[indices[0]]))
            fit_success.append(bool(arrays.group_fit_success[indices[0]]))

        if det_id is None:
            continue

        table = _build_table(noll_indices, rows)

        table.meta = _table_metadata(noll_indices, det_names_by_side, visit_id, cam_name, band, visit_info)
        table.meta["estimatorInfo"] = {"fwhm": fwhm, "fit_success": fit_success}

        tables[det_id] = _finalize_table(
            table,
            deviation_columns,
            combine_zernikes,
            do_blur_clip=do_blur_clip,
            blur_clip_min_rows=blur_clip_min_rows,
        )
        if log is not None:
            log.info(
                "zernikes[%d] (%s): %d rows, %d successful fits",
                det_id,
                corner,
                len(groups),
                int(np.sum(fit_success)),
            )

    return tables


def _finalize_table(
    table: QTable,
    deviation_columns: Sequence[str],
    combine_zernikes: CombineZernikesBaseTask,
    do_blur_clip: bool,
    blur_clip_min_rows: int,
) -> QTable:
    """NaN out failed fits, fill the average row, then blur clip.

    Mirrors the tail of `CalcZernikesTask.run`.

    Parameters
    ----------
    table : `astropy.table.QTable`
        The per-corner table, with its leading average row and one data
        row per fit group.
    deviation_columns : sequence of `str`
        The ``Z{j}_deviation`` column names to NaN out for failed fits.
    combine_zernikes : `CombineZernikesBaseTask`
        The combine subtask, run to fill the average row.
    do_blur_clip : `bool`
        Sigma clip donuts with outlier blur.
    blur_clip_min_rows : `int`
        Minimum data rows for blur clipping to run.

    Returns
    -------
    `astropy.table.QTable`
        The finalized table, with failed fits NaN'd out, the average row
        filled (or left NaN and marked unused when no fit succeeded), and
        blur clipping applied when enabled.
    """
    fit_success = np.asarray(table.meta["estimatorInfo"]["fit_success"], dtype=bool)
    n_rows = len(fit_success)

    if not fit_success.any():
        # Nothing to average. The average row stays NaN and is marked unused,
        # but the table is still emitted: consumers read it like any other, and
        # a missing average row would be an IndexError for them.
        table["used"][table["label"] == "average"] = False
        table.meta["estimatorInfo"]["blur_clipped"] = [False] * n_rows
        return table

    # +1 to skip the average row.
    for idx in np.where(~fit_success)[0] + 1:
        for col in deviation_columns:
            table[col][idx] = np.nan

    table = combine_zernikes.run(table).combinedTable

    if do_blur_clip and n_rows >= blur_clip_min_rows:
        table = blurClipZkTable(table)
    else:
        # Written even when skipped, so the key is present and uniformly shaped
        # in every mode. Below the threshold mad_std cannot flag anything, and
        # blurClipZkTable would additionally overwrite the configured combine's
        # average with an unweighted mean for no gain.
        table.meta["estimatorInfo"]["blur_clipped"] = [False] * n_rows

    return table
