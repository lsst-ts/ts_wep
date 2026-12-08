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

__all__ = [
    "CalcZernikesTaskConnections",
    "CalcZernikesTaskConfig",
    "CalcZernikesTask",
    "blurClipZkTable",
]

import abc
import time
from itertools import zip_longest
from typing import Any, Sequence, cast

import astropy.units as u
import numpy as np
from astropy.stats import sigma_clip
from astropy.table import QTable, vstack

import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
from lsst.daf.butler import DataCoordinate, DatasetRef, DatasetType, Registry
from lsst.geom import radians
from lsst.ip.isr import IntrinsicZernikes
from lsst.pipe.base import (
    InputQuantizedConnection,
    OutputQuantizedConnection,
    QuantumContext,
    connectionTypes,
)
from lsst.ts.wep.task.combineZernikesMeanTask import CombineZernikesMeanTask
from lsst.ts.wep.task.combineZernikesSigmaClipTask import CombineZernikesSigmaClipTask
from lsst.ts.wep.task.donutStamps import DonutStamp, DonutStamps
from lsst.ts.wep.task.donutStampSelectorTask import DonutStampSelectorTask
from lsst.ts.wep.task.estimateZernikesDanishTask import EstimateZernikesDanishTask
from lsst.utils.timer import timeMethod

pos2f_dtype = np.dtype([("x", "<f4"), ("y", "<f4")])
intra_focal_ids = set([192, 196, 200, 204])
extra_focal_ids = set([191, 195, 199, 203])


def lookupIntrinsicZernikes(
    datasetType: DatasetType, registry: Registry, dataId: DataCoordinate, collections: Sequence[str]
) -> list[DatasetRef | None]:
    """Assumes that the dataId is always for the extra focal at present"""
    detector = dataId["detector"]
    isCornerChip = (detector in intra_focal_ids) or (detector in extra_focal_ids)

    refs = [registry.findDataset(datasetType, dataId, collections=collections, timespan=dataId.timespan)]
    if isCornerChip:  # we're running a CWFS pair, not a FAM image
        dataId2 = DataCoordinate.standardize(dataId, detector=int(dataId["detector"]) + 1)
        refs.append(
            registry.findDataset(datasetType, dataId2, collections=collections, timespan=dataId.timespan)
        )
    return refs


def blurClipZkTable(zkTable: QTable) -> QTable:
    """Sigma clip donuts whose blur (fwhm) is an outlier, then re-average.

    Rows flagged as outliers have ``used`` set False and the ``average`` row is
    recomputed over the survivors with an unweighted mean.  Requires
    ``meta["estimatorInfo"]["fwhm"]``, one entry per non-average row, and
    exactly one leading ``average`` row: the fwhm list is indexed with
    ``useIdx - 1`` to account for it.

    Note this deliberately recomputes the average with
    `CombineZernikesMeanTask` rather than whatever combine task produced the
    incoming average, since flipping ``used`` invalidates it.

    Parameters
    ----------
    zkTable : astropy.table.QTable
        Zernike table.  Modified in place, and also returned via the copy the
        combine step makes.

    Returns
    -------
    astropy.table.QTable
        Zernike table where donuts with outlier donut blur values
        have been changed to false and the average recomputed.
    """
    useIdx = np.where((zkTable["used"]) & (zkTable["label"] != "average"))[0]
    # account for average row with "- 1" on index below
    fwhmList = np.array(zkTable.meta["estimatorInfo"]["fwhm"])[useIdx - 1]
    blurMask = sigma_clip(fwhmList, stdfunc="mad_std", sigma_lower=99).mask
    dropIdx = useIdx[np.where(blurMask)[0]]
    zkTable["used"][dropIdx] = False
    zkTable.meta["estimatorInfo"]["blur_clipped"] = np.isin(np.arange(1, len(zkTable)), dropIdx).tolist()
    # Calculate the average correctly
    combineZernikesMean = CombineZernikesMeanTask().combineZernikes(zkTable)

    return combineZernikesMean


class CalcZernikesTaskConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("visit", "detector", "instrument", "physical_filter"),  # type: ignore
):
    donutStampsExtra = connectionTypes.Input(
        doc="Extra-focal Donut Postage Stamp Images",
        dimensions=("visit", "detector", "instrument"),
        storageClass="StampsBase",
        name="donutStampsExtra",
    )
    donutStampsIntra = connectionTypes.Input(
        doc="Intra-focal Donut Postage Stamp Images",
        dimensions=("visit", "detector", "instrument"),
        storageClass="StampsBase",
        name="donutStampsIntra",
    )
    intrinsicZernikes = connectionTypes.PrerequisiteInput(
        doc="Intrinsic Zernike calibration for the instrument",
        dimensions=("detector", "instrument", "physical_filter"),
        storageClass="IsrCalib",
        name="intrinsicZernikes",
        multiple=True,
        isCalibration=True,
        lookupFunction=lookupIntrinsicZernikes,  # type: ignore
        minimum=0,
    )
    outputZernikesRaw = connectionTypes.Output(
        doc="Zernike Coefficients from all donuts",
        dimensions=("visit", "detector", "instrument"),
        storageClass="NumpyArray",
        name="zernikeEstimateRaw",
    )
    outputZernikesAvg = connectionTypes.Output(
        doc="Zernike Coefficients averaged over donuts",
        dimensions=("visit", "detector", "instrument"),
        storageClass="NumpyArray",
        name="zernikeEstimateAvg",
    )
    zernikes = connectionTypes.Output(
        doc="Zernike Coefficients for individual donuts and average over donuts",
        dimensions=("visit", "detector", "instrument"),
        storageClass="AstropyQTable",
        name="zernikes",
    )
    donutQualityTable = connectionTypes.Output(
        doc="Quality information for donuts",
        dimensions=("visit", "detector", "instrument"),
        storageClass="AstropyQTable",
        name="donutQualityTable",
    )


class CalcZernikesTaskConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=CalcZernikesTaskConnections,  # type: ignore
):
    estimateZernikes: pexConfig.ConfigurableField = pexConfig.ConfigurableField(
        target=EstimateZernikesDanishTask,
        doc=str(
            "Choice of task to estimate Zernikes from pairs of donuts. "
            + "(the default is EstimateZernikesTieTask)"
        ),
    )
    combineZernikes: pexConfig.ConfigurableField = pexConfig.ConfigurableField(
        target=CombineZernikesSigmaClipTask,
        doc=str(
            "Choice of task to combine the Zernikes from pairs of "
            + "donuts into a single value for the detector. (The default "
            + "is CombineZernikesSigmaClipTask.)"
        ),
    )
    donutStampSelector: pexConfig.ConfigurableField = pexConfig.ConfigurableField(
        target=DonutStampSelectorTask,
        doc="How to select donut stamps.",
    )
    doDonutStampSelector: pexConfig.Field = pexConfig.Field(
        doc="Whether or not to run donut stamp selector."
        + "If this is False, then we do not get donutQualityTable."
        + "(The default is True). It is also possible to run"
        + "donut stamp selector (with this config set to True), but"
        + "turn off doSelection config inside the donut stamp selector,"
        + "which would return all donuts as selected, as well as"
        + "returning a quality table.",
        dtype=bool,
        default=True,
    )
    doBlurClip: pexConfig.Field = pexConfig.Field(
        doc="Remove donuts with outlier donut blur fwhm from" + "final averages.", dtype=bool, default=True
    )


class CalcZernikesTask(pipeBase.PipelineTask, metaclass=abc.ABCMeta):
    """Base class for calculating Zernike coeffs from pairs of DonutStamps.

    This class joins the EstimateZernikes and CombineZernikes subtasks to
    be run on sets of DonutStamps.
    """

    ConfigClass = CalcZernikesTaskConfig
    _DefaultName = "calcZernikesBaseTask"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Create subtasks
        config = cast(CalcZernikesTaskConfig, self.config)

        self.estimateZernikes = config.estimateZernikes
        self.makeSubtask("estimateZernikes")
        self.nollIndices = self.estimateZernikes.config.nollIndices

        self.combineZernikes = config.combineZernikes
        self.makeSubtask("combineZernikes")

        self.donutStampSelector = config.donutStampSelector
        self.makeSubtask("donutStampSelector")

        self.doDonutStampSelector = config.doDonutStampSelector
        self.doBlurClip = config.doBlurClip

        # Initialize the donut stamps to empty placeholders
        self.stampsExtra = DonutStamps([])
        self.stampsIntra = DonutStamps([])

        # Intrinsic Zernike calibrations are assigned per-quantum in run().
        # They stay None when the instrument is allowed to run without them.
        self.intrinsicZernikesExtra: IntrinsicZernikes | None = None
        self.intrinsicZernikesIntra: IntrinsicZernikes | None = None

    def _unpackStampData(self, stamp: DonutStamp | None) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
        """Unpack data from the stamp object, handling None stamps.

        Parameters
        ----------
        stamp : DonutStamp or None
            The DonutStamp object to unpack data from.

        Returns
        -------
        fieldAngle : `astropy.units.Quantity`
            The field angle of the stamp in degrees.
        centroid : `astropy.units.Quantity`
            The centroid position of the stamp in pixels.
        intrinsics : `astropy.units.Quantity`
            The intrinsic Zernike coefficients for the stamp in microns.
        """
        if stamp is None:
            fieldAngle = np.array(np.nan, dtype=pos2f_dtype) * u.deg
            centroid = np.array((np.nan, np.nan), dtype=pos2f_dtype) * u.pixel
            intrinsics = np.full(len(self.nollIndices), np.nan) * u.micron
        else:
            fieldAngle = np.array(stamp.calcFieldXY(), dtype=pos2f_dtype) * u.deg
            centroid = (
                np.array(
                    (stamp.centroid_position.x, stamp.centroid_position.y),
                    dtype=pos2f_dtype,
                )
                * u.pixel
            )
            if stamp.defocal_type == "extra":
                intrinsicCalib = self.intrinsicZernikesExtra
                rotAngle = self.stampsExtra.metadata["BORESIGHT_ROT_ANGLE_RAD"]
                parallacticAngle = self.stampsExtra.metadata["BORESIGHT_PAR_ANGLE_RAD"]
            else:
                intrinsicCalib = self.intrinsicZernikesIntra
                rotAngle = self.stampsIntra.metadata["BORESIGHT_ROT_ANGLE_RAD"]
                parallacticAngle = self.stampsIntra.metadata["BORESIGHT_PAR_ANGLE_RAD"]

            if intrinsicCalib is None:
                # No intrinsic Zernike calibration available (allowed for
                # instruments that do not require one, e.g. LATISS).
                intrinsics = np.full(len(self.nollIndices), np.nan) * u.micron
            else:
                # stamp.calcFieldXY() returns coordinates in the DVCS, which is
                # equivalent to swapping x and y from CCS. So the first element
                # of fieldAngle is the CCS y-coordinate and the second is the
                # CCS x-coordinate, which is what IntrinsicZernikes expects.
                ccs_y, ccs_x = fieldAngle.value.tolist()
                # Calculate the rotTelPos from the boresight rotation angle
                # in the stamp metadata. This is
                # needed for the intrinsic Zernike calculation.
                # getIntrinsicZernikes expects rotTelPos in degrees, so
                # convert from radians with asDegrees().
                rtp = (parallacticAngle * radians - rotAngle * radians - (np.pi / 2 * radians)).asDegrees()
                # getIntrinsicZernikes returns shape (1, nNoll) for a single
                # field point; squeeze to 1-D so it lines up with the
                # per-Zernike row assignment in createZkTable.
                intrinsics = (
                    np.atleast_1d(
                        np.squeeze(
                            intrinsicCalib.getIntrinsicZernikes(
                                field_x=ccs_x,
                                field_y=ccs_y,
                                rotTelPos=rtp,
                                noll_indices=self.nollIndices,
                            )
                        )
                    )
                    * u.micron
                )

        return fieldAngle, centroid, intrinsics

    def initZkTable(self) -> QTable:
        """Initialize the table to store the Zernike coefficients

        Returns
        -------
        table : `astropy.table.QTable`
            Table to store the Zernike coefficients
        """
        dtype = [
            ("label", "<U12"),
            ("used", np.bool_),
            ("intra_field", pos2f_dtype),
            ("extra_field", pos2f_dtype),
            ("intra_centroid", pos2f_dtype),
            ("extra_centroid", pos2f_dtype),
            ("intra_mag", "<f4"),
            ("extra_mag", "<f4"),
            ("intra_sn", "<f4"),
            ("extra_sn", "<f4"),
            ("intra_entropy", "<f4"),
            ("extra_entropy", "<f4"),
            ("intra_frac_bad_pix", "<f4"),
            ("extra_frac_bad_pix", "<f4"),
            ("intra_max_power_grad", "<f4"),
            ("extra_max_power_grad", "<f4"),
            ("intra_donut_id", "<U21"),
            ("extra_donut_id", "<U21"),
        ]
        for j in self.nollIndices:
            dtype.append((f"Z{j}", "<f4"))
        for j in self.nollIndices:
            dtype.append((f"Z{j}_intrinsic", "<f4"))
        for j in self.nollIndices:
            dtype.append((f"Z{j}_deviation", "<f4"))

        table = QTable(dtype=dtype)

        # Assign units where appropriate
        table["intra_field"].unit = u.deg
        table["extra_field"].unit = u.deg
        table["intra_centroid"].unit = u.pixel
        table["extra_centroid"].unit = u.pixel
        for j in self.nollIndices:
            table[f"Z{j}"].unit = u.nm
        for j in self.nollIndices:
            table[f"Z{j}_intrinsic"].unit = u.nm
        for j in self.nollIndices:
            table[f"Z{j}_deviation"].unit = u.nm

        table.add_row(
            {
                "label": "average",
                "used": True,
                **{f"Z{j}": np.nan * u.micron for i, j in enumerate(self.nollIndices)},
                **{f"Z{j}_intrinsic": np.nan * u.micron for i, j in enumerate(self.nollIndices)},
                **{f"Z{j}_deviation": np.nan * u.micron for i, j in enumerate(self.nollIndices)},
                "intra_field": np.nan,
                "extra_field": np.nan,
                "intra_centroid": np.nan,
                "extra_centroid": np.nan,
                "intra_mag": np.nan,
                "extra_mag": np.nan,
                "intra_sn": np.nan,
                "extra_sn": np.nan,
                "intra_entropy": np.nan,
                "extra_entropy": np.nan,
                "intra_frac_bad_pix": np.nan,
                "extra_frac_bad_pix": np.nan,
                "intra_max_power_grad": np.nan,
                "extra_max_power_grad": np.nan,
                "intra_donut_id": "",
                "extra_donut_id": "",
            }
        )

        return table

    def createZkTable(self, zkCoeffRaw: pipeBase.Struct) -> QTable:
        """Create the Zernike table to store Zernike Coefficients.

        Note this is written with the assumption that either extraStamps or
        intraStamps MIGHT be empty. This is because calcZernikesUnpairedTask
        also uses this method.

        Parameters
        ----------
        zkCoeffRaw: pipeBase.Struct
            All zernikes returned by self.estimateZernikes.run(...)

        Returns
        -------
        table : `astropy.table.QTable`
            Table with the Zernike coefficients
        """
        zkTable = self.initZkTable()
        for i, (intra, extra, zk) in enumerate(
            zip_longest(
                self.stampsIntra,
                self.stampsExtra,
                zkCoeffRaw.zernikes,
            )
        ):
            # If zk is None, we need to stop. This can happen when running
            # paired Zernike estimation and the number of intra/extra stamps
            # is not the same
            if zk is None:
                break

            # Assign units
            zk = zk * u.micron

            # Unpack data from stamps, handling cases with None stamps
            intraAngle, intraCentroid, intraIntrinsics = self._unpackStampData(intra)
            extraAngle, extraCentroid, extraIntrinsics = self._unpackStampData(extra)

            # Average the intrinsics
            intrinsics = np.nanmean((intraIntrinsics, extraIntrinsics), axis=0) * u.micron

            # Calculate the wavefront deviation
            deviation = zk - intrinsics

            row: dict = dict()
            row["label"] = f"pair{i + 1}"
            row["used"] = False  # Placeholder for now
            row.update({f"Z{j}": zk[i] for i, j in enumerate(self.nollIndices)})
            row.update({f"Z{j}_intrinsic": intrinsics[i] for i, j in enumerate(self.nollIndices)})
            row.update({f"Z{j}_deviation": deviation[i] for i, j in enumerate(self.nollIndices)})
            row["intra_field"] = intraAngle
            row["extra_field"] = extraAngle
            row["intra_centroid"] = intraCentroid
            row["extra_centroid"] = extraCentroid
            for key in ["MAG", "SN", "ENTROPY", "FRAC_BAD_PIX", "MAX_POWER_GRAD", "DONUT_ID"]:
                for stamps, foc in [
                    (self.stampsIntra, "intra"),
                    (self.stampsExtra, "extra"),
                ]:
                    if len(stamps) > 0 and key in stamps.metadata:
                        val = stamps.metadata.getArray(key)[i]
                    else:
                        val = "" if key == "DONUT_ID" else np.nan
                    row[f"{foc}_{key.lower()}"] = val
            zkTable.add_row(row)

        zkTable.meta = self.createZkTableMetadata()

        return zkTable

    def createZkTableMetadata(self) -> dict:
        """Create the metadata for the Zernike table.

        Returns
        -------
        metadata : dict
            Metadata for the Zernike table
        """
        meta: dict = {}
        meta["intra"] = {}
        meta["extra"] = {}
        cam_name = None

        if not self.stampsIntra.metadata and not self.stampsExtra.metadata:
            raise ValueError("No metadata in either DonutStamps object. Cannot create Zk table metadata.")

        for dict_, stamps in [
            (meta["intra"], self.stampsIntra),
            (meta["extra"], self.stampsExtra),
        ]:
            if not stamps.metadata:
                continue
            dict_["det_name"] = stamps.metadata["DET_NAME"]
            dict_["visit"] = stamps.metadata["VISIT"]
            dict_["dfc_dist"] = stamps.metadata["DFC_DIST"]
            dict_["band"] = stamps.metadata["BANDPASS"]
            dict_["boresight_rot_angle_rad"] = stamps.metadata["BORESIGHT_ROT_ANGLE_RAD"]
            dict_["boresight_par_angle_rad"] = stamps.metadata["BORESIGHT_PAR_ANGLE_RAD"]
            dict_["boresight_alt_rad"] = stamps.metadata["BORESIGHT_ALT_RAD"]
            dict_["boresight_az_rad"] = stamps.metadata["BORESIGHT_AZ_RAD"]
            dict_["boresight_ra_rad"] = stamps.metadata["BORESIGHT_RA_RAD"]
            dict_["boresight_dec_rad"] = stamps.metadata["BORESIGHT_DEC_RAD"]
            dict_["mjd"] = stamps.metadata["MJD"]
            if cam_name is None:
                cam_name = stamps.metadata["CAM_NAME"]

        meta["cam_name"] = cam_name
        meta["noll_indices"] = self.nollIndices.list()
        meta["opd_columns"] = [f"Z{j}" for j in self.nollIndices]
        meta["intrinsic_columns"] = [f"Z{j}_intrinsic" for j in self.nollIndices]
        meta["deviation_columns"] = [f"Z{j}_deviation" for j in self.nollIndices]

        if self.stampsIntra.metadata and self.stampsExtra.metadata:
            assert self.stampsIntra.metadata["CAM_NAME"] == self.stampsExtra.metadata["CAM_NAME"]

        return meta

    def empty(
        self, qualityTable: QTable | None = None, zernikeTable: QTable | None = None
    ) -> pipeBase.Struct:
        """Return empty results if no donuts are available. If
        it is a result of no quality donuts we still include the
        quality table results instead of an empty quality table.

        Parameters
        ----------
        qualityTable : astropy.table.QTable
            Quality table created with donut stamp input.
        zernikeTable : astropy.table.QTable
            Zernike table created with donut stamp input.

        Returns
        -------
        lsst.pipe.base.Struct
            Empty output tables for zernikes. Empty quality table
            if no donuts. Otherwise contains quality table
            with donuts that all failed to pass quality check.
        """
        qualityTableCols = [
            "SN",
            "ENTROPY",
            "ENTROPY_SELECT",
            "SN_SELECT",
            "FINAL_SELECT",
            "RADIUS",
            "RADIUS_FAIL_FLAG",
            "DEFOCAL_TYPE",
            "DONUT_ID",
        ]
        if qualityTable is None:
            donutQualityTable = QTable({name: [] for name in qualityTableCols})
        else:
            donutQualityTable = qualityTable

        if zernikeTable is None:
            zkTable = self.initZkTable()
            zkTable.meta = self.createZkTableMetadata()
        else:
            zkTable = zernikeTable

        # An empty result has no usable average, so always mark the average
        # row as not used. This holds the invariant that an all-NaN average
        # row is never flagged "used", letting downstream consumers (e.g.
        # MTAOS) reject it via the "used" flag rather than inspecting values.
        zkTable["used"][zkTable["label"] == "average"] = False

        return pipeBase.Struct(
            outputZernikesRaw=np.atleast_2d(np.full(len(self.nollIndices), np.nan)),
            outputZernikesAvg=np.atleast_2d(np.full(len(self.nollIndices), np.nan)),
            zernikes=zkTable,
            donutQualityTable=donutQualityTable,
        )

    def blurClip(self, zkTable: QTable) -> QTable:
        """
        Look at the donut blur values returned for all values in a sensor and
        use sigma clipping to remove donuts that are outliers.

        Parameters
        ----------
        zkTable : astropy.table.QTable
            Zernike table.

        Returns
        -------
        astropy.table.QTable
            Zernike table where donuts with outlier donut blur values
            have been changed to false and the average recomputed.
        """
        return blurClipZkTable(zkTable)

    def _getTaskNameOrLabel(self) -> str:
        """Identify this task for log messages.

        Uses the runtime class so that subclasses which inherit ``runQuantum``
        (e.g. ``CalcZernikesNeuralTask``) report themselves rather than the
        base class, plus the configured task label where it is available and
        differs from the class name.

        Returns
        -------
        prefix : `str`
            Either ``"ClassName"`` or ``"ClassName (taskLabel)"``.
        """
        className = type(self).__name__
        try:
            label = self.getName()
        except Exception:  # logging must never break the task
            label = None
        if label and label != className:
            return f"{className} ({label})"
        return className

    def _finalizeZernikes(
        self, zkCoeffRaw: pipeBase.Struct, zkTable: QTable, donutQualityTable: QTable
    ) -> pipeBase.Struct:
        """Finish processing the Zernike table by checking for fit failures,
        combining Zernikes, and applying blur clipping.

        Parameters
        ----------
        zkCoeffRaw : np.ndarray
            Raw Zernike coefficients.
        zkTable : astropy.table.QTable
            Zernike table.
        donutQualityTable : astropy.table.QTable
            Donut quality table.

        Returns
        -------
        lsst.pipe.base.Struct
            Struct with outputZernikesAvg, outputZernikesRaw,
            zernikes, and donutQualityTable.
        """
        # If we have a fit failure recorded then replace Zernikes
        # with NaNs for those donuts so we don't use them in combining.
        if "fit_success" in zkTable.meta["estimatorInfo"].keys():
            fitSuccess = zkTable.meta["estimatorInfo"]["fit_success"]
            if np.sum(fitSuccess) == 0:
                self.log.info("All donuts had fit failures. Returning empty results.")
                # all donuts are fit failures, so none are blur clipped
                zkTable.meta["estimatorInfo"]["blur_clipped"] = [False] * (len(zkTable) - 1)
                return self.empty(qualityTable=donutQualityTable, zernikeTable=zkTable)
            failIdx = np.where(~np.array(fitSuccess))[0]
            for j in self.nollIndices:
                zkTable[f"Z{j}"][failIdx + 1] = np.nan  # +1 to skip average row
                zkTable[f"Z{j}_deviation"][failIdx + 1] = np.nan

        # Combine Zernikes
        zkTable = self.combineZernikes.run(zkTable).combinedTable

        # Implement Blur Clip
        if self.doBlurClip and ("fwhm" in zkTable.meta["estimatorInfo"].keys()):
            zkTable = self.blurClip(zkTable)

        avg = zkTable[zkTable["label"] == "average"]
        outputZernikesAvg = np.array([avg[col].to_value("um")[0] for col in avg.meta["opd_columns"]])

        return pipeBase.Struct(
            outputZernikesAvg=np.atleast_2d(np.array(outputZernikesAvg)),
            outputZernikesRaw=np.atleast_2d(np.array(zkCoeffRaw.zernikes)),
            zernikes=zkTable,
            donutQualityTable=donutQualityTable,
        )

    def runQuantum(
        self,
        butlerQC: QuantumContext,
        inputRefs: InputQuantizedConnection,
        outputRefs: OutputQuantizedConnection,
    ) -> None:
        taskName = self._getTaskNameOrLabel()

        loadStart = time.perf_counter()
        inputs = butlerQC.get(inputRefs)
        loadFinished = time.perf_counter()
        self.log.info(f"{taskName}: runQuantum read took {loadFinished - loadStart:.3f} s")

        # The lookup function returns the intrinsic Zernike calibrations in
        # [extra, intra] order: a single shared calibration for full-array
        # mode (same detector for both defocal types), one per detector for
        # corner wavefront sensors, and none for instruments without a
        # calibration (e.g. LATISS). Resolve the ordering here so that ``run``
        # receives the extra- and intra-focal calibrations explicitly, rather
        # than relying on the list ordering inside ``run`` where it could be
        # set incorrectly when running interactively.
        #
        # Pop the loaded calibrations out of ``inputs`` so they are not also
        # forwarded via ``**inputs`` (``run`` has no ``intrinsicZernikes``
        # parameter) and so we work with the actual ``IntrinsicZernikes``
        # objects rather than the ``DatasetRef``s in ``inputRefs``.
        intrinsicZernikes = inputs.pop("intrinsicZernikes")

        if len(intrinsicZernikes) == 0:
            intrinsicZernikesExtra = None
            intrinsicZernikesIntra = None
            intrinsicMetadata = None
        elif len(intrinsicZernikes) == 1:
            intrinsicZernikesExtra = intrinsicZernikes[0]
            intrinsicZernikesIntra = intrinsicZernikes[0]
            intrinsicMetadata = [inputRefs.intrinsicZernikes[0]] * 2
        else:
            detectors = [ref.dataId["detector"] for ref in inputRefs.intrinsicZernikes]
            intrinsicMetadata = [inputRefs.intrinsicZernikes[0], inputRefs.intrinsicZernikes[1]]
            if detectors[0] < detectors[1]:
                intrinsicZernikes.reverse()
                intrinsicMetadata.reverse()
            intrinsicZernikesIntra, intrinsicZernikesExtra = intrinsicZernikes

        runStart = time.perf_counter()
        outputs = self.run(
            **inputs,
            intrinsicZernikesExtra=intrinsicZernikesExtra,
            intrinsicZernikesIntra=intrinsicZernikesIntra,
            numCores=butlerQC.resources.num_cores,
        )
        runFinished = time.perf_counter()
        self.log.info(f"{taskName}: run() took {runFinished - runStart:.3f} s")

        # Add provenance in the metadata recording which intrinsic Zernike
        # calibration datasets were used for each defocal type.
        metaAddStart = time.perf_counter()
        if intrinsicMetadata is not None:
            for defocal, intrinsicRef in zip(["intra", "extra"], intrinsicMetadata):
                outputs.zernikes.meta[f"butler_intrinsic_{defocal}_run"] = intrinsicRef.run
                outputs.zernikes.meta[f"butler_intrinsic_{defocal}_uuid"] = str(intrinsicRef.id)
        else:
            for defocal in ["intra", "extra"]:
                outputs.zernikes.meta[f"butler_intrinsic_{defocal}_run"] = None
                outputs.zernikes.meta[f"butler_intrinsic_{defocal}_uuid"] = None
        metaAddFinished = time.perf_counter()
        self.log.info(f"{taskName}: runQuantum metadata update took {metaAddFinished - metaAddStart:.3f} s")

        # Write the outputs to the output collection
        putStart = time.perf_counter()
        butlerQC.put(outputs, outputRefs)
        putFinished = time.perf_counter()
        self.log.info(f"{taskName}: runQuantum writes took {putFinished - putStart:.3f} s")

    @timeMethod
    def run(
        self,
        donutStampsExtra: DonutStamps,
        donutStampsIntra: DonutStamps,
        intrinsicZernikesExtra: IntrinsicZernikes | None = None,
        intrinsicZernikesIntra: IntrinsicZernikes | None = None,
        numCores: int = 1,
    ) -> pipeBase.Struct:
        # If no donuts are in the donutCatalog for a set of exposures
        # in one of the sides of focus, then attempt to get the zernikes
        # by fitting the donut radius. If that fails, return empty struct.
        self.stampsExtra = donutStampsExtra
        self.stampsIntra = donutStampsIntra
        if len(self.stampsExtra) == 0 or len(self.stampsIntra) == 0:
            return self.empty()

        # Run donut stamp selection. By default, doSelection is turned on,
        # and we select only donuts that pass the criteria.
        # We are always provided with donut quality table.
        if self.doDonutStampSelector:
            self.log.info("Running Donut Stamp Selector")
            selectionExtra = self.donutStampSelector.run(self.stampsExtra)
            selectionIntra = self.donutStampSelector.run(self.stampsIntra)
            donutExtraQuality = selectionExtra.donutsQuality
            donutIntraQuality = selectionIntra.donutsQuality
            selectedExtraStamps = selectionExtra.donutStampsSelect
            selectedIntraStamps = selectionIntra.donutStampsSelect
            donutExtraQuality["DEFOCAL_TYPE"] = "extra"
            donutIntraQuality["DEFOCAL_TYPE"] = "intra"
            donutQualityTable = vstack([donutExtraQuality, donutIntraQuality])

            # If no donuts get selected, also attempt to
            # to compute the Z4 from donut radius fit.
            # If unsuccessful, return empty struct.
            if len(selectedExtraStamps) == 0 or len(selectedIntraStamps) == 0:
                self.log.info("No donut stamps were selected.")
                return self.empty(qualityTable=donutQualityTable)
        else:
            self.log.info("Not running Donut Stamp Selector")
            donutQualityTable = QTable([])
            selectedExtraStamps = self.stampsExtra
            selectedIntraStamps = self.stampsIntra

        # Update stampsExtra and stampsIntra with the selected donuts
        self.stampsExtra = selectedExtraStamps
        self.stampsIntra = selectedIntraStamps

        # Assign the intrinsic Zernike calibrations. These inputs are optional:
        # LATISS has no intrinsic Zernike calibration and may run without one,
        # but the LSST cameras require it. The extra- and intra-focal
        # calibrations are passed in explicitly (see ``runQuantum``) so we do
        # not rely on any list ordering here.
        if intrinsicZernikesExtra is None and intrinsicZernikesIntra is None:
            cameraName = self.stampsExtra[0].cam_name
            if cameraName == "LATISS":
                self.log.warning(
                    "No intrinsic Zernike calibration found for %s; proceeding "
                    "without it. Intrinsic and deviation columns will be NaN.",
                    cameraName,
                )
            else:
                raise RuntimeError(
                    f"No intrinsic Zernike calibration found for instrument "
                    f"{cameraName!r}, which requires one. Provide an input "
                    f"collection containing the 'intrinsicZernikes' calibration."
                )
        self.intrinsicZernikesExtra = intrinsicZernikesExtra
        self.intrinsicZernikesIntra = intrinsicZernikesIntra

        # Estimate Zernikes from the collection of selected stamps
        self.log.info("Starting Zernike Estimation")
        zkCoeffRaw = self.estimateZernikes.run(self.stampsExtra, self.stampsIntra, numCores=numCores)

        # Save the outputs in the table
        zkTable = self.createZkTable(zkCoeffRaw)
        zkTable.meta["estimatorInfo"] = dict(zkCoeffRaw.wfEstInfo)

        zkStruct = self._finalizeZernikes(zkCoeffRaw, zkTable, donutQualityTable)

        return zkStruct
