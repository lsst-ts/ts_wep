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

"""The per-corner ``donutBlitzZernikes`` output table.

`CalcZernikesTask` emits one ``zernikes`` table per corner, dimensioned
``(visit, detector, instrument)`` and keyed on the extra-focal detector.  This
rebuilds that shape from blitz's per-donut catalog.

Unlike that table this one is a plain `astropy.table.Table` written under the
``ArrowAstropy`` storage class, so a consumer can read its metadata cheaply
from the parquet footer (``parameters={"strip_astropy_meta_yaml": False,
"columns": ["label"]}``) without materializing the Zernike columns.  Parquet
cannot hold the structured ``(x, y)`` dtype or `Quantity` columns the canonical
schema uses, so the field/centroid positions are flattened into scalar
``_x``/``_y`` columns and units ride on each column's ``.unit`` rather than on
`Quantity` values.  Consumers therefore read ``(table[col] * table[col].unit)``
instead of ``table[col].to(...)``; this schema no longer mirrors the non-blitz
``zernikes`` table byte-for-byte.

It is also a deliberate *subset* of that schema.  Two families of column are
absent:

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

__all__ = ["build_zernikes_tables", "build_empty_zernikes_table"]

from collections.abc import Sequence
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.table import QTable, Table

from lsst.ts.wep.task.calcZernikesTask import blurClipZkTable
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

# The catalog columns the tables are built from.
_CATALOG_COLUMNS = (
    "band",
    "group_id",
    "group_fwhm",
    "group_fit_success",
    "det_name",
    "det_id",
    "donut_id",
    "thx_ccs",
    "thy_ccs",
    "x_det",
    "y_det",
    "photo_mag",
    "snr",
    "zk_deviation_ccs",
)

# The two sides of focus, as the column-name prefixes the schema uses.
_SIDES = ("intra", "extra")

# The output is a plain `astropy.table.Table`, not a `QTable`: the
# `ArrowAstropy` storage class this is written under persists through parquet,
# whose column-by-column conversion rejects both structured (x, y) dtypes and
# the `Quantity` columns a `QTable` carries. So the field/centroid positions
# are flattened into scalar `_x`/`_y` columns and every value is a bare float,
# with the unit carried on the column's `.unit` (set in `_init_table`): degrees
# for `_field_*`, pixels for `_centroid_*`, nanometres for the Zernikes. Values
# must already be in those units -- nothing is unit-converted on insert.


def _empty_side_values() -> dict:
    """Column values for a side with no single donut to describe it.

    Used both where a side has no donuts at all (an unpaired row, or a
    one-sided corner) and where it has several (a joint fit), since in neither
    case is there one field position or centroid that the row can honestly
    report.

    Returns
    -------
    `dict`
        Column values for one side of focus, with all-NaN ``field_x`` /
        ``field_y`` / ``centroid_x`` / ``centroid_y``, NaN ``mag`` and ``sn``,
        and an empty ``donut_id`` string.
    """
    return {
        "field_x": np.nan,
        "field_y": np.nan,
        "centroid_x": np.nan,
        "centroid_y": np.nan,
        "mag": np.nan,
        "sn": np.nan,
        "donut_id": "",
    }


def _side_values(rows: QTable) -> dict:
    """Column values describing one side of focus of one fit group.

    Populated only when the side has exactly one donut; zero or several both
    yield `_empty_side_values`.  See the module docstring: a joint fit has no
    single field point, so reporting one donut's as the row's would imply a
    precision the fit does not have.

    Parameters
    ----------
    rows : `astropy.table.QTable`
        The catalog rows for one side of focus of one fit group.

    Returns
    -------
    `dict`
        Column values for the side: ``field_x`` / ``field_y`` and
        ``centroid_x`` / ``centroid_y`` scalar (x, y) entries, ``mag``, ``sn``,
        and ``donut_id``.  When ``rows`` does not contain exactly one donut,
        the result of `_empty_side_values` is returned instead.
    """
    if len(rows) != 1:
        return _empty_side_values()

    row = rows[0]
    # The schema's field angles are DVCS, which is CCS with x and y swapped
    # (sitcomtn-003); blitz stores CCS. `DonutStamp.calcFieldXY` is the
    # non-blitz source of these and returns DVCS, as confirmed by
    # CalcZernikesTask unpacking it into (ccs_y, ccs_x).
    thx_ccs = row["thx_ccs"].to_value(u.deg)
    thy_ccs = row["thy_ccs"].to_value(u.deg)
    return {
        "field_x": thy_ccs,
        "field_y": thx_ccs,
        "centroid_x": float(row["x_det"].to_value(u.pix)),
        "centroid_y": float(row["y_det"].to_value(u.pix)),
        "mag": float(row["photo_mag"].to_value(u.mag)),
        "sn": float(row["snr"]),
        "donut_id": str(row["donut_id"]),
    }


def _init_table(noll_indices: Sequence[int]) -> Table:
    """An empty table of the output schema, with its leading average row.

    Follows `CalcZernikesTask.initZkTable`, minus the columns this output does
    not carry.  The ``average`` row comes first and is all-NaN until a combine
    task fills it; exactly one leading average row is required, since
    `blurClipZkTable` indexes the per-row fwhm list with ``useIdx - 1`` and the
    fit-failure NaN-out uses ``failIdx + 1``.

    Parameters
    ----------
    noll_indices : sequence of `int`
        The Noll indices that were fitted, one ``Z{j}_deviation`` column
        added per index.

    Returns
    -------
    `astropy.table.Table`
        An empty table of the output schema whose only row is the leading
        all-NaN ``average`` row.
    """
    dtype: list[tuple] = [("label", "<U12"), ("used", np.bool_)]
    # The field/centroid positions are flattened into scalar `_x`/`_y` columns
    # (see the module docstring) so the table serializes through parquet; their
    # units are set on the columns once the table is built.
    for side in _SIDES:
        dtype.append((f"{side}_field_x", "<f4"))
        dtype.append((f"{side}_field_y", "<f4"))
        dtype.append((f"{side}_centroid_x", "<f4"))
        dtype.append((f"{side}_centroid_y", "<f4"))
    # Then the remaining scalar columns
    for side in _SIDES:
        dtype.append((f"{side}_mag", "<f4"))
        dtype.append((f"{side}_sn", "<f4"))
        dtype.append((f"{side}_donut_id", "<U21"))
    for j in noll_indices:
        dtype.append((f"Z{j}_deviation", "<f4"))

    table = Table(dtype=dtype)
    for side in _SIDES:
        table[f"{side}_field_x"].unit = u.deg
        table[f"{side}_field_y"].unit = u.deg
        table[f"{side}_centroid_x"].unit = u.pixel
        table[f"{side}_centroid_y"].unit = u.pixel
    for j in noll_indices:
        table[f"Z{j}_deviation"].unit = u.nm

    empty = {side: _empty_side_values() for side in _SIDES}
    table.add_row(
        {
            "label": "average",
            "used": True,
            **{f"Z{j}_deviation": np.nan for j in noll_indices},
            **{f"{side}_{key}": value for side in _SIDES for key, value in empty[side].items()},
        }
    )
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


def _groups_by_corner(catalog: QTable) -> dict[str, dict[str, QTable]]:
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

    Parameters
    ----------
    catalog : `astropy.table.QTable`
        The per-donut catalog.

    Returns
    -------
    `dict` [`str`, `dict` [`str`, `astropy.table.QTable`]]
        One entry per corner, each mapping ``group_id`` to the catalog
        rows for that fit group.  Corners with no groups map to an empty
        dict.
    """
    by_corner: dict[str, dict[str, QTable]] = {corner: {} for corner in CORNER_PAIRS}
    if len(catalog) == 0:
        return by_corner

    group_ids = np.asarray(catalog["group_id"], dtype=str)
    for group_id in dict.fromkeys(group_ids):  # preserves first-seen order
        if not group_id:
            continue
        rows = catalog[group_ids == group_id]
        corner = None
        for det_name in np.asarray(rows["det_name"], dtype=str):
            corner = CORNER_BY_DET_NAME.get(str(det_name))
            if corner is not None:
                break
        if corner is None:
            continue
        by_corner[corner][group_id] = rows
    return by_corner


def _extra_focal_det_id(rows: QTable) -> int | None:
    """The SW0 (extra-focal) detector id for the corner these rows belong to.

    The corner's two detector ids are always adjacent with SW0 first, so
    either side answers for the pair: an intra-focal row gives it away as
    ``det_id - 1``.  That matters because a corner whose SW0 detector
    contributed no donuts still needs a key to be written under.

    Parameters
    ----------
    rows : `astropy.table.QTable`
        The catalog rows for one fit group of a corner.

    Returns
    -------
    `int` or `None`
        The extra-focal (SW0) detector id, or `None` if no recognized
        corner detector is found among the rows.
    """
    for det_name, det_id in zip(
        np.asarray(rows["det_name"], dtype=str), np.asarray(rows["det_id"], dtype=int)
    ):
        side = CORNER_DEFOCAL_BY_DET_NAME.get(str(det_name))
        if side == "extra":
            return int(det_id)
        if side == "intra":
            return int(det_id) - 1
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
) -> dict[int, Table]:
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
    dict [`int`, `astropy.table.Table`]
        One table per corner that contributed at least one fit, keyed by
        the corner's extra-focal (SW0) detector id.  Corners absent from
        the catalog are omitted entirely rather than written empty.
    """
    noll_indices = [int(j) for j in noll_indices]
    prefix = _LABEL_PREFIX[wf_mode]
    deviation_columns = [f"Z{j}_deviation" for j in noll_indices]

    if len(catalog) == 0:
        return {}
    # Selecting rows copies every column, and the catalog's images are large.
    catalog = catalog[list(_CATALOG_COLUMNS)]
    band = str(catalog["band"][0])

    tables: dict[int, Table] = {}
    for corner, groups in _groups_by_corner(catalog).items():
        if not groups:
            continue

        sw0, sw1 = CORNER_PAIRS[corner]
        det_names_by_side: dict[str, str | None] = {"extra": None, "intra": None}
        radius_by_side: dict[str, float | None] = {"extra": None, "intra": None}
        det_id = None
        table = _init_table(noll_indices)
        fwhm: list[float] = []
        fit_success: list[bool] = []

        for i, rows in enumerate(groups.values()):
            if det_id is None:
                det_id = _extra_focal_det_id(rows)

            det_names = np.asarray(rows["det_name"], dtype=str)
            sides = np.array([CORNER_DEFOCAL_BY_DET_NAME.get(str(n), "") for n in det_names])
            for side in _SIDES:
                side_rows = rows[sides == side]
                if len(side_rows) > 0:
                    det_names_by_side[side] = sw1 if side == "intra" else sw0
                    if radius_by_side[side] is None:
                        # Measured per exposure, so one radius per detector:
                        # the first donut on the side answers for all of them.
                        radius_by_side[side] = float(side_rows["donut_radius"][0].to_value(u.pix))

            row: dict = {"label": f"{prefix}{i + 1}", "used": False}
            for side in _SIDES:
                for key, value in _side_values(rows[sides == side]).items():
                    row[f"{side}_{key}"] = value

            # Every member row of a group carries the same replicated fit, so
            # the first answers for all of them.
            zk_deviation = np.asarray(rows["zk_deviation_ccs"][0].to_value(u.micron), dtype=float)
            for j, col in zip(noll_indices, deviation_columns):
                value = zk_deviation[j] if j < len(zk_deviation) else np.nan
                row[col] = value * 1e3
            table.add_row(row)

            fwhm.append(float(rows["group_fwhm"][0].to_value(u.arcsec)))
            fit_success.append(bool(rows["group_fit_success"][0]))

        if det_id is None:
            continue

        table.meta = _table_metadata(noll_indices, det_names_by_side, visit_id, cam_name, band, visit_info)
        for side in _SIDES:
            # A side with no donuts keeps the empty `meta[side]` from
            # `_table_metadata`; there is no measured radius to report for it.
            if radius_by_side[side] is not None:
                table.meta[side]["donut_radius"] = radius_by_side[side]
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


def build_empty_zernikes_table(
    noll_indices: Sequence[int],
    det_names_by_side: dict[str, str | None],
    visit_id: int,
    cam_name: str = "",
    band: str = "",
    visit_info: VisitInfo | None = None,
) -> Table:
    """An empty ``zernikes`` table for a corner that produced no fit.

    A corner the pipeline covered but that yielded no fittable donuts still
    needs a dataset written, so a waiting consumer (MTAOS) sees the corner
    *was* processed rather than blocking on a dataset that never arrives.  The
    table carries only its leading ``average`` row, marked ``used = False`` and
    all-NaN, which is the signal every reader already uses to skip a corner
    with no valid Zernikes.

    The metadata is built exactly as for a populated table -- the per-side
    ``det_name``, ``visit``, ``band``, and boresight/mjd are all known for the
    corner regardless of whether any donut was fit.  Only ``donut_radius`` is
    absent: with no donuts there is no measured radius to report.

    Parameters
    ----------
    noll_indices : sequence of `int`
        The Noll indices that would have been fitted, so the deviation
        columns match those of the populated tables for the same visit.
    det_names_by_side : `dict` [`str`, `str` or `None`]
        Detector name for each side of focus (``"intra"``/``"extra"``); both
        are known for a covered corner, but either may be `None`.
    visit_id : `int`
        The visit this table is for.
    cam_name : `str`, optional
        Camera name for ``meta["cam_name"]``.
    band : `str`, optional
        Photometric band for each side's metadata entry.
    visit_info : `lsst.afw.image.VisitInfo`, optional
        Read for the boresight angles and mjd in ``meta``.

    Returns
    -------
    `astropy.table.Table`
        A table of the output schema whose only row is the all-NaN
        ``average`` row, marked unused.
    """
    noll_indices = [int(j) for j in noll_indices]
    table = _init_table(noll_indices)
    table["used"][table["label"] == "average"] = False
    table.meta = _table_metadata(
        noll_indices,
        det_names_by_side,
        visit_id=visit_id,
        cam_name=cam_name,
        band=band,
        visit_info=visit_info,
    )
    table.meta["estimatorInfo"] = {"fwhm": [], "fit_success": [], "blur_clipped": []}
    return table


def _finalize_table(
    table: Table,
    deviation_columns: Sequence[str],
    combine_zernikes: CombineZernikesBaseTask,
    do_blur_clip: bool,
    blur_clip_min_rows: int,
) -> Table:
    """NaN out failed fits, fill the average row, then blur clip.

    Mirrors the tail of `CalcZernikesTask.run`.

    Parameters
    ----------
    table : `astropy.table.Table`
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
    `astropy.table.Table`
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
