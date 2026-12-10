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

__all__ = ["CombineZernikesWeightedTask", "CombineZernikesWeightedConfig"]

import numpy as np
from astropy.table import Table

from lsst.ts.wep.task.combineZernikesSigmaClipTask import (
    CombineZernikesSigmaClipTask,
    CombineZernikesSigmaClipTaskConfig,
)


def _weightedMean(vals: np.ndarray, weights: np.ndarray | None) -> np.float64:
    """Compute a weighted mean of finite values.

    Parameters
    ----------
    vals : `numpy.ndarray`
        Values to average.
    weights : `numpy.ndarray` or None
        Weights for each value. If None, an unweighted mean is used.

    Returns
    -------
    mean : `np.float64`
        Weighted mean of finite values, or NaN if none are finite.
    """
    finite = np.isfinite(vals)
    if not np.any(finite):
        return np.float64(np.nan)
    if weights is None:
        return np.nanmean(vals)
    return np.average(vals[finite], weights=weights[finite])


class CombineZernikesWeightedConfig(CombineZernikesSigmaClipTaskConfig):
    """Configuration for CombineZernikesWeightedTask."""

    pass


class CombineZernikesWeightedTask(CombineZernikesSigmaClipTask):
    """Combine Zernike coefficients using sigma clipping then weighted average.

    Inherits sigma clipping from ``CombineZernikesSigmaClipTask`` to reject
    outlier pairs, then applies a confidence-weighted average over the
    remaining pairs using weights from
    ``zkTable.meta["estimatorInfo"]["weight"]``, set by the estimator task
    (e.g. AiDonut).
    """

    ConfigClass = CombineZernikesWeightedConfig

    def _combineZernikes(self, zkTable: Table) -> Table:
        """Combine Zernike coefficients with sigma clipping then weighted mean.

        Parameters
        ----------
        zkTable : `astropy.table.Table`
            Table of Zernike coefficients to combine.

        Returns
        -------
        zkTable : `astropy.table.Table`
            Table with the average row updated using weighted mean over
            sigma-clipped pairs.
        """
        # Let sigma clip parent set used flags and reject outlier pairs.
        super()._combineZernikes(zkTable)

        # Redo the average using weights over the sigma-clipped survivors.
        # Slice column then mask for efficiency.
        useIdx = np.where(zkTable["used"][zkTable["label"] != "average"])[0]

        estimatorInfo = zkTable.meta.get("estimatorInfo", {})
        weight = estimatorInfo.get("weight", None)
        if weight is not None:
            weight = np.array(weight)
            weight = weight[useIdx]
            if np.all(np.isfinite(weight)) and weight.sum() > 0:
                weight = weight / weight.sum()
            else:
                weight = None

        def _mean(vals: np.ndarray) -> np.float64:
            return _weightedMean(vals, weight)

        zkColumns = (
            zkTable.meta["opd_columns"]
            + zkTable.meta["intrinsic_columns"]
            + zkTable.meta["deviation_columns"]
        )
        for col in zkColumns:
            self._setAvg(zkTable, col, _mean, useIdx=useIdx)
        return zkTable
