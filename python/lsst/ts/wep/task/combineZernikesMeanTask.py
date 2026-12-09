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

__all__ = ["CombineZernikesMeanTask"]

import numpy as np
from astropy.table import Table

from lsst.ts.wep.task.combineZernikesBase import CombineZernikesBaseTask


class CombineZernikesMeanTask(CombineZernikesBaseTask):
    """
    Combine the raw Zernike measurements into an average
    measurement with an unweighted mean.
    """

    def _combineZernikes(self, zkTable: Table) -> Table:
        # Use all donuts where used is True (no rejection
        # in this simple mean but will leave out previous rejections)
        # Slice column then mask for efficiency.
        useIdx = np.where(zkTable["used"][zkTable["label"] != "average"])[0]

        # Calculate mean of every Zernike column
        zk_columns = (
            zkTable.meta["opd_columns"]
            + zkTable.meta["intrinsic_columns"]
            + zkTable.meta["deviation_columns"]
        )
        for col in zk_columns:
            self._setAvg(zkTable, col, np.nanmean, useIdx=useIdx)

        return zkTable
