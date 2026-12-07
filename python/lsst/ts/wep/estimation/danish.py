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

__all__ = ["DanishAlgorithm"]

import logging
import warnings
from typing import Callable

import danish
import galsim
import numpy as np
from galsim import GalSimFFTSizeError
from packaging import version as pkg_version
from scipy.ndimage import binary_erosion
from scipy.optimize import OptimizeResult, least_squares
from scipy.stats import median_abs_deviation

from lsst.ts.wep import Image, ImageMapper, Instrument
from lsst.ts.wep.estimation.observingConditions import ObservingConditions
from lsst.ts.wep.estimation.wfAlgorithm import WfAlgorithm
from lsst.ts.wep.utils import WfAlgorithmName, binArray


class DanishAlgorithm(WfAlgorithm):
    """Wavefront estimation algorithm class for Danish.

    The Danish algorithm is based on Janish 2012:
    http://hdl.handle.net/1721.1/78543
    Implemented and improved by Josh Meyers:
    https://github.com/jmeyers314/danish

    Parameters
    ----------
    lstsqKwargs : dict, optional
        A dictionary containing any of the keyword arguments for
        scipy.optimize.least_squares, except `fun`, `x0`, `jac`, or `args`.
    binning : int, optional
        Binning factor to apply to the donut stamps before estimating
        Zernike coefficients. The default value of 1 means no binning.
    jointFitPair : bool, optional
        Whether to jointly fit intra/extra pairs, when a pair is provided.
        If False, Zernikes are estimated for each individually, then
        averaged. (the default is True)
    modelSpiderShadows: bool = False,
        Whether to include the spider shadows or not in the danish forward
        model.
    bkgOrder: int = 0,
        The order of the background polynomial to fit. A value of -1 means
        no background fitting, a value of 0 is a constant background, etc.
    doAoiThroughput : bool, optional
        Whether to apply angle-of-incidence throughput correction in the
        danish forward model. (the default is False)
    systematicLossAlpha : float, optional
        Fractional systematic uncertainty for the loss function. The
        effective per-pixel variance becomes var + model + (alpha*model)**2,
        which caps per-pixel SNR. A value of 0 (the default) recovers the
        standard chi-squared loss.
    atmMode : `str` or None, optional
        Atmospheric PSF parameterization.  'fwhm' for scalar FWHM (default),
        'ixx' for second moment tensor (Ixx, Ixy, Iyy) in arcsec^2.
    """

    def __init__(
        self,
        lstsqKwargs: dict | None = None,
        binning: int = 1,
        jointFitPair: bool = True,
        modelSpiderShadows: bool = False,
        bkgOrder: int = 0,
        doAoiThroughput: bool = False,
        systematicLossAlpha: float = 0.0,
        triangleMode: bool = False,
        atmMode: str = "fwhm",
    ) -> None:
        self.binning = binning
        self.lstsqKwargs = lstsqKwargs if lstsqKwargs is not None else {}
        self.jointFitPair = jointFitPair
        self.modelSpiderShadows = modelSpiderShadows
        self.bkgOrder = bkgOrder
        self.atmMode = atmMode
        self.doAoiThroughput = doAoiThroughput
        self.systematicLossAlpha = systematicLossAlpha
        self.triangleMode = triangleMode
        self.log = logging.getLogger(__name__)

        # Verify danish version for required features
        if self.triangleMode:
            danish_version = pkg_version.parse(danish.__version__)
            required_version = pkg_version.parse("1.2")
            if danish_version < required_version:
                raise RuntimeError(
                    f"Danish version 1.2 or above is required for the triangleMode feature. "
                    f"Current danish version: {danish.__version__}"
                )
        elif self.doAoiThroughput or self.systematicLossAlpha != 0.0:
            danish_version = pkg_version.parse(danish.__version__)
            required_version = pkg_version.parse("1.1")
            if danish_version < required_version:
                raise RuntimeError(
                    f"Danish version 1.1 or above is required for the "
                    f"doAoiThroughput and systematicLossAlpha features. "
                    f"Current danish version: {danish.__version__}"
                )

        galsim.errors.raise_fft_size_error = True

    @property
    def requiresPairs(self) -> bool:
        """Whether the algorithm requires pairs to estimate Zernikes."""
        return False

    @property
    def binning(self) -> int:
        """Binning factor to apply to donut stamps."""
        return self._binning

    @binning.setter
    def binning(self, value: int) -> None:
        """Set the binning factor to apply to the donut stamps.

        Parameters
        ----------
        value : int
            The binning factor. A value of 1 means no binning.
        """
        if not isinstance(value, int):
            raise TypeError("binning must be an integer.")
        if value < 1:
            raise ValueError("binning must be greater than or equal to 1.")
        self._binning = value

    @property
    def lstsqKwargs(self) -> dict:
        """Keyword arguments for scipy.optimize.least_squares"""
        return self._lstsqKwargs

    @lstsqKwargs.setter
    def lstsqKwargs(self, value: dict | None) -> None:
        """Set the keyword arguments for scipy.optimize.least_squares.

        Parameters
        ----------
        value : dict, optional
            A dictionary containing any of the keyword arguments for
            scipy.optimize.least_squares, except `fun`, `x0`, `jac`, or `args`.
            (the default is an empty dictionary)
        """
        # If None, get empty dictionary
        if value is None:
            value = dict()

        # Cast to a dict
        value = dict(value)

        # Make sure these keys are not provided
        notAllowed = ["fun", "x0", "jac", "args"]
        for key in notAllowed:
            if key in value:
                raise KeyError(f"Please do not provide '{key}' in lstsqKwargs.")

        self._lstsqKwargs = value

    @property
    def jointFitPair(self) -> bool:
        """Whether to jointly fit intra/extra pairs."""
        return self._jointFitPair

    @jointFitPair.setter
    def jointFitPair(self, value: bool) -> None:
        """Whether to jointly fit intra/extra pairs, when a pair is provided.

        Parameters
        ----------
        value : bool
            Whether to jointly fit intra/extra pairs, when a pair is provided.
            If False, Zernikes are estimated for each individually, then
            averaged.
        """
        if not isinstance(value, bool):
            raise TypeError("jointFitPair must be a bool.")
        self._jointFitPair = value

    @property
    def triangleMode(self) -> bool:
        """Whether to use the triangle mode in the danish forward model."""
        return self._triangleMode

    @triangleMode.setter
    def triangleMode(self, value: bool) -> None:
        """Whether to use the triangle mode in the danish forward model.

        Parameters
        ----------
        value : bool
            Whether to use the triangle mode in the danish forward model.
        """
        if not isinstance(value, bool):
            raise TypeError("triangleMode must be a bool.")
        self._triangleMode = value

    @property
    def history(self) -> dict:
        """The algorithm history.

        The history is a dictionary that contains intermediate products
        from the Zernike fitting. The dict contains entries for "intra"
        and/or "extra", plus the final zernike estimate under "zk".

        The "intra" and "extra" entries are dictionaries that contain the
        following entries
            - "image" - the image that is being fit
            - "variance" - the background variance that was used for fitting
            - "nollIndices" - Noll indices for which Zernikes are estimated
            - "zkStart" - the starting Zernike coefficients
            - "lstsqResult" - dictionary of results returned by least_squares
            - "zkFit" - the Zernike coefficients fit to the donut
            - "zkSum" - zkFit + the intrinsic Zernikes
            - "model" - the final forward-modeled donut image
            - "GalSimFFTSizeError" - whether this was hit during least_squares

        Note the units for all Zernikes are in meters, and all Zernikes start
        with Noll index 4.
        """
        return super().history

    def _prepDanish(
        self,
        image: Image,
        zkStart: np.ndarray,
        nollIndices: np.ndarray,
        instrument: Instrument,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        # Warn about using Danish for blended donuts
        if np.isfinite(image.blendOffsets).sum() > 0:
            warnings.warn("Danish is currently only setup for non-blended donuts.")

        # Create reference Zernikes by adding off-axis coefficients to zkStart
        offAxisCoeff = instrument.getOffAxisCoeff(
            image.fieldAngle[0],
            image.fieldAngle[1],
            image.defocalType,
            image.bandLabel,
            nollIndicesModel=np.arange(0, 79),
            nollIndicesIntr=nollIndices,
        )
        zkRef = offAxisCoeff.copy()
        zkRef[nollIndices] += zkStart

        # Prepare the image array and background noise estimate
        img, backgroundStd = self.prepImage(image, zkStart, instrument)

        # Convert field angle from degrees to radians
        angle = np.deg2rad(image.fieldAngle)

        return img, angle, zkRef, backgroundStd

    def prepImage(
        self,
        image: Image,
        zkStart: np.ndarray,
        instrument: Instrument,
    ) -> tuple[np.ndarray, float]:
        """Prepare a donut stamp image for danish.

        This creates the background mask if needed, estimates the background
        noise, subtracts the median background, applies binning, and trims the
        image to an odd size. It is useful both for fitting and for preparing
        donut stamps for plotting.

        Parameters
        ----------
        image : Image
            The ts_wep image of the donut stamp. Note the image array is
            modified in place by subtracting the median background.
        zkStart : np.ndarray
            The starting point for the Zernikes, used to create the background
            mask if one does not already exist.
        instrument : Instrument
            The ts_wep Instrument.

        Returns
        -------
        np.ndarray
            The prepared image array.
        float
            The robust estimate of the background noise standard deviation.
        """
        # Create the background mask if it does not exist
        if image.maskBackground is None:
            mapper = ImageMapper(instrument, "offAxis")
            mapper.createImageMasks(image, zkStart)

        # Grow the mask edges by 10 pixels.
        maskBackground = binary_erosion(image.maskBackground, iterations=10)

        # Robust estimate of background noise by looking at
        # shift-and-delta. This should still be masked to
        # avoid the donut pixels themselves which have signal
        # and higher variance.
        backgroundStd = median_abs_deviation(
            (image.image[1:] - image.image[:-1])[maskBackground[:-1, :]],
            scale="normal",
        ) / np.sqrt(2.0)

        # danish expects background to be subtracted out, so we
        # subtract the median background value from the image.
        backgroundMedian = np.median(image.image[maskBackground])
        image.image -= backgroundMedian

        # Get the image array
        img = image.image

        if self.binning > 1:
            img = binArray(img, self.binning)
            backgroundStd /= self.binning

        # If size of image is even, cut off final row/column
        if img.shape[0] % 2 == 0:
            img = img[:-1, :-1]

        return img, backgroundStd

    def _estimateSingleZk(
        self,
        image: Image,
        zkStart: np.ndarray,
        nollIndices: np.ndarray,
        instrument: Instrument,
        factory: danish.DonutFactory,
        saveHistory: bool,
        loss_fn: Callable | None = None,
    ) -> tuple[np.ndarray, dict, dict]:
        """Estimate Zernikes (in meters) for a single donut stamp.

        Parameters
        ----------
        image : Image
            The ts_wep image of the donut stamp
        zkStart : np.ndarray
            The starting point for the Zernikes
        nollIndices : np.ndarray
            Noll indices for which to estimate Zernikes
        instrument : Instrument
            The ts_wep Instrument
        factory : danish.DonutFactory
            The Danish donut factory
        saveHistory : bool
            Whether to create a history to be saved
        loss_fn : callable or None, optional
            Loss function to pass to SingleDonutModel.
            If None, the danish default (chi2_loss) is used.
            (the default is None)

        Returns
        -------
        np.ndarray
            The Zernike coefficients (in meters) for Noll indices >= 4
        dict
            The single-stamp history. This is empty if saveHistory is False.
        dict
            Output from the danish algorithm to pass on as metadata.
        """
        img, angle, zkRef, backgroundStd = self._prepDanish(
            image=image,
            zkStart=zkStart,
            nollIndices=nollIndices,
            instrument=instrument,
        )

        # Create the Danish donut model
        model_kwargs: dict = {}
        if loss_fn is not None:
            model_kwargs["loss_fn"] = loss_fn
        model = danish.SingleDonutModel(
            factory,
            z_ref=zkRef,
            z_terms=nollIndices,
            thx=angle[0],
            thy=angle[1],
            npix=img.shape[0],
            bkg_order=self.bkgOrder,
            atm_mode=self.atmMode,
            **model_kwargs,
        )

        # Create the initial guess for the model parameters
        if self.atmMode == "fwhm":
            fwhm = 1.0
            Ixx = None
            Iyy = None
            Ixy = None
            fwhm_bounds = [0.1, 5.0]
            Ixx_bounds = None
            Iyy_bounds = None
            Ixy_bounds = None
        else:
            fwhm = None
            Ixx = 1.0
            Iyy = 1.0
            Ixy = 0.0
            fwhm_bounds = None
            Ixx_bounds = [0.1, 5.0]
            Iyy_bounds = [0.1, 5.0]
            Ixy_bounds = [-5.0, 5.0]

        x0 = model.pack_params(
            flux=np.sum(img),
            dx=0.0,
            dy=0.0,
            fwhm=fwhm,
            Ixx=Ixx,
            Iyy=Iyy,
            Ixy=Ixy,
            bkg=[0.0] * model.nbkg,
            z_fit=[0.0] * len(nollIndices),
        )

        bounds = model.pack_params(
            flux=[0.0, np.inf],
            dx=[-np.inf, np.inf],
            dy=[-np.inf, np.inf],
            fwhm=fwhm_bounds,
            Ixx_bounds=Ixx_bounds,
            Iyy_bounds=Iyy_bounds,
            Ixy_bounds=Ixy_bounds,
            bkg=[[-np.inf, np.inf]] * model.nbkg,
            z_fit=[[-np.inf, np.inf]] * len(nollIndices),
        )
        bounds = [list(b) for b in zip(*bounds)]

        self.log.info("Starting least squares optimization.")
        opt_result_keys = ["nit", "nfev", "cost"]

        def callback(*, intermediate_result: OptimizeResult) -> None:
            self.log.info(
                "Iter: %i, Total nfev: %i, Cost: %f",
                *(intermediate_result[key] for key in opt_result_keys),
            )

        # Use scipy to optimize the parameters
        try:
            # Reject images with non-positive flux before fitting.
            # A negative sum means the donut is corrupted (e.g. bad
            # amplifier, saturation bleed) and would produce NaN in
            # the Jacobian, crashing SVD.
            if np.sum(img) <= 0:
                raise ValueError(f"Non-positive image flux (sum={np.sum(img):.1f})")

            result = least_squares(
                model.chi,
                jac=model.jac,
                x0=x0,
                args=(img, backgroundStd**2),
                callback=callback,
                **self.lstsqKwargs,
            )
            result = dict(result)

            # Unpack the parameters
            params = model.unpack_params(result["x"])
            flux = params["flux"]
            dx = params["dx"]
            dy = params["dy"]
            if self.atmMode == "fwhm":
                fwhm = params["fwhm"]
                Ixx = None
                Iyy = None
                Ixy = None
            else:
                fwhm = None
                Ixx = params["Ixx"]
                Iyy = params["Iyy"]
                Ixy = params["Ixy"]
            bkg = params["bkg"]
            zkFit = np.array(params["z_fit"])

            # Add the starting zernikes back into the result
            zkSum = zkFit + zkStart

            # Flag that we didn't hit GalSimFFTSizeError
            galSimFFTSizeError = False

            # Compute the model image
            modelImage = model.model(**params)

            # Calculate chi-square
            # For more info, see comment in _estimatePairZk.
            chi = np.array(model.chi(result["x"], img, backgroundStd**2))
            chi_sq = np.sum(chi**2) / (len(chi) - len(result["x"]))
            self.log.info("Chi-square: %.2f", chi_sq)
            exception_status = ""

        # Sometimes this happens with Danish :(
        except (GalSimFFTSizeError, ValueError) as e:
            if isinstance(e, GalSimFFTSizeError) or any(
                msg in str(e)
                for msg in [
                    "zero-size array",
                    "cannot convert float NaN to integer",
                    "must not contain infs or NaNs",
                    "Non-positive image flux",
                ]
            ):
                self.log.warning(f"Returning nans for fit due to following error: {str(e)}")
            else:
                raise
            exception_status = str(e)

            # Fill dummy objects
            result = dict()
            zkFit = np.full_like(zkStart, np.nan)
            zkSum = np.full_like(zkStart, np.nan)
            fwhm = np.nan
            Ixx = np.nan
            Iyy = np.nan
            Ixy = np.nan
            dx = np.nan
            dy = np.nan
            flux = np.nan
            chi_sq = np.nan
            bkg = ()
            modelImage = np.full_like(img, np.nan)

            # Flag the error
            galSimFFTSizeError = True

        if saveHistory:
            # Save the history
            hist = {
                "image": img.copy(),
                "variance": backgroundStd**2,
                "nollIndices": nollIndices.copy(),
                "zkStart": zkStart.copy(),
                "lstsqResult": result,
                "zkFit": zkFit.copy(),
                "zkSum": zkSum.copy(),
                "model": modelImage,
                "GalSimFFTSizeError": galSimFFTSizeError,
            }

        else:
            hist = {}

        # Save model scalars
        zkMeta = {
            "fwhm": fwhm,
            "Ixx": Ixx,
            "Iyy": Iyy,
            "Ixy": Ixy,
            "model_dx": dx,
            "model_dy": dy,
            "chi_square": chi_sq,
            "model_flux": flux,
            "model_bkg": bkg,
            "exception_status": exception_status,
            "model_img": modelImage,
            "binning": self.binning,
            "algo": "danish",
        }

        # Save scalar metadata from least_squares
        for key in ["cost", "optimality", "nfev", "njev", "status", "success"]:
            zkMeta[f"lstsq_{key}"] = result.get(key, None)

        # If least_squares failed, mark fit as unsuccessful
        # This includes reaching the maximum number of function evaluations
        zkMeta["fit_success"] = (zkMeta["lstsq_success"] or 0) > 0

        return zkSum, hist, zkMeta

    def _estimatePairZk(
        self,
        I1: Image,
        I2: Image | None,
        zkStartI1: np.ndarray,
        zkStartI2: np.ndarray | None,
        nollIndices: np.ndarray,
        instrument: Instrument,
        factory: danish.DonutFactory,
        saveHistory: bool,
        loss_fn: Callable | None = None,
    ) -> tuple[np.ndarray, dict, dict]:
        """Estimate Zernikes (in meters) for pairs of donut stamps.

        Parameters
        ----------
        I1 : Image
            An Image object containing an intra- or extra-focal donut image.
        I2 : Image or None
            A second image, on the opposite side of focus from I1. Can be None.
        zkStartI1 : np.ndarray
            The starting Zernikes for I1 (in meters, for Noll indices >= 4)
        zkStartI2 : np.ndarray or None
            The starting Zernikes for I2 (in meters, for Noll indices >= 4)
        nollIndices : np.ndarray
            Noll indices for which you wish to estimate Zernike coefficients.
        instrument : Instrument
            The Instrument object associated with the DonutStamps.
        factory : danish.DonutFactory
            The Danish donut factory
        saveHistory : bool
            Whether to save the algorithm history in the self.history
            attribute. If True, then self.history contains information
            about the most recent time the algorithm was run.
        loss_fn : callable or None, optional
            Loss function to pass to DZMultiDonutModel.
            If None, the danish default (chi2_loss) is used.
            (the default is None)

        Returns
        -------
        np.ndarray
            The Zernike coefficients (in meters) for Noll indices >= 4
        dict
            The single-stamp history. This is empty if saveHistory is False.
        dict
            Output from the danish algorithm to pass on as metadata.
        """
        # Prep quantities for both images
        img1, angle1, zkRef1, backgroundStd1 = self._prepDanish(
            image=I1,
            zkStart=zkStartI1,
            nollIndices=nollIndices,
            instrument=instrument,
        )
        assert I2 is not None  # guaranteed by caller when jointFitPair is True
        img2, angle2, zkRef2, backgroundStd2 = self._prepDanish(
            image=I2,
            zkStart=zkStartI2,
            nollIndices=nollIndices,
            instrument=instrument,
        )

        # Package these into lists for Danish
        imgs = [img1, img2]
        thxs = [angle1[0], angle2[0]]
        thys = [angle1[1], angle2[1]]
        zkRefs = [zkRef1, zkRef2]
        skyLevels = [backgroundStd1**2, backgroundStd2**2]

        # Create Double Zernike tuples
        dzTerms = [(1, j) for j in nollIndices]

        # Set field radius to max value from mask params
        fieldRadius = np.deg2rad(
            np.max(
                [
                    edge["thetaMax"]
                    for key, item in instrument.maskParams.items()
                    if key != "Spider_3D"
                    for edge in item.values()
                ]
            )
        )

        # Create model
        self.log.info("Creating multi-donut model with danish.")
        model_kwargs = {}
        if loss_fn is not None:
            model_kwargs["loss_fn"] = loss_fn
        model = danish.DZMultiDonutModel(
            factory,
            z_refs=zkRefs,
            dz_terms=dzTerms,
            field_radius=fieldRadius,
            thxs=thxs,
            thys=thys,
            npix=imgs[0].shape[0],
            bkg_order=self.bkgOrder,
            atm_mode=self.atmMode,
            **model_kwargs,
            # galsim_params={'maximum_fft_size': 65536}
        )

        # Initial guess
        # Floor flux at 1.0 to avoid negative values after background
        # subtraction, which would violate the [0, inf] bound.
        # A near-zero or negative flux means the donut is likely not going
        # to be useful; the fit will either converge to something sensible
        # or result in a poor chi-square that can be filtered downstream.
        fluxes_init = [np.clip(np.sum(img), 1e3, 1e8) for img in imgs]

        if self.atmMode == "fwhm":
            fwhm = 1.0
            Ixx = None
            Iyy = None
            Ixy = None
            fwhm_bounds = [0.1, 5.0]
            Ixx_bounds = None
            Iyy_bounds = None
            Ixy_bounds = None
        else:
            fwhm = None
            Ixx = 1.0
            Iyy = 1.0
            Ixy = 0.0
            fwhm_bounds = None
            Ixx_bounds = [0.1, 5.0]
            Iyy_bounds = [0.1, 5.0]
            Ixy_bounds = [-5.0, 5.0]

        x0 = model.pack_params(
            fluxes=fluxes_init,
            dxs=[0.0, 0.0],
            dys=[0.0, 0.0],
            fwhm=fwhm,
            Ixx=Ixx,
            Iyy=Iyy,
            Ixy=Ixy,
            bkgs=[[0.0] * model.nbkg] * 2,
            wavefront_params=[0.0] * len(dzTerms),
        )

        # FWHM is the 6th (counting from 0) fit variable
        # set bounds between 0.1 and 5.0 arcsec.
        bounds = model.pack_params(
            fluxes=[[0.0, np.inf]] * len(imgs),
            dxs=[[-np.inf, np.inf]] * len(imgs),
            dys=[[-np.inf, np.inf]] * len(imgs),
            fwhm=fwhm_bounds,
            Ixx_bounds=Ixx_bounds,
            Iyy_bounds=Iyy_bounds,
            Ixy_bounds=Ixy_bounds,
            bkgs=[[[-np.inf, np.inf]] * model.nbkg] * 2,
            wavefront_params=[[-np.inf, np.inf]] * len(dzTerms),
        )
        bounds = [list(b) for b in zip(*bounds)]

        # Safety net: clamp x0 to lie within bounds in case any
        # parameter (not just flux) ends up outside the allowed range.
        # Log diagnostics before clamping so we can see the raw values.

        # Log initial guess and bounds for diagnostics
        self.log.info("Starting least squares optimization.")
        self.log.info(
            "Pair fit raw img sums: [%.4f, %.4f], floored flux x0: [%.4f, %.4f]",
            np.sum(img1),
            np.sum(img2),
            fluxes_init[0],
            fluxes_init[1],
        )
        self.log.info(
            "Pair fit img1 shape=%s min=%.4f max=%.4f sum=%.4f, img2 shape=%s min=%.4f max=%.4f sum=%.4f",
            img1.shape,
            img1.min(),
            img1.max(),
            np.sum(img1),
            img2.shape,
            img2.min(),
            img2.max(),
            np.sum(img2),
        )
        self.log.info(
            "Pair fit backgroundStd1=%.4f, backgroundStd2=%.4f",
            backgroundStd1,
            backgroundStd2,
        )

        # Check for x0 vs bounds violations before clamping
        lb, ub = np.array(bounds[0]), np.array(bounds[1])
        x0_arr = np.array(x0)
        violations = np.where((x0_arr < lb) | (x0_arr > ub))[0]
        if len(violations) > 0:
            self.log.warning(
                "Pair fit x0 VIOLATES BOUNDS at indices %s: x0=%s, lower=%s, upper=%s. Clamping to bounds.",
                violations,
                x0_arr[violations],
                lb[violations],
                ub[violations],
            )

        # Apply the clamp
        x0 = np.clip(x0, bounds[0], bounds[1])

        opt_result_keys = ["nit", "nfev", "cost"]

        def callback(*, intermediate_result: OptimizeResult) -> None:
            self.log.info(
                "Iter: %i, Total nfev: %i, Cost: %f",
                *(intermediate_result[key] for key in opt_result_keys),
            )

        # Use scipy to optimize the parameters
        try:
            # Reject images with non-positive flux before fitting.
            # A negative sum means the donut is corrupted (e.g. bad
            # amplifier, saturation bleed) and would produce NaN in
            # the Jacobian, crashing SVD.
            for i, (img, label) in enumerate([(img1, "img1"), (img2, "img2")]):
                if np.sum(img) <= 0:
                    raise ValueError(f"Non-positive image flux in {label} (sum={np.sum(img):.1f})")

            result = least_squares(
                model.chi,
                jac=model.jac,
                x0=x0,
                args=(imgs, skyLevels),
                bounds=bounds,
                callback=callback,
                **self.lstsqKwargs,
            )
            result = dict(result)

            # Unpack the parameters
            params = model.unpack_params(result["x"])
            fluxes = params["fluxes"]
            dxs = params["dxs"]
            dys = params["dys"]
            if self.atmMode == "fwhm":
                fwhm = params["fwhm"]
                Ixx = None
                Iyy = None
                Ixy = None
            else:
                fwhm = None
                Ixx = params["Ixx"]
                Iyy = params["Iyy"]
                Ixy = params["Ixy"]

            bkgs = params["bkgs"]
            zkFit = params["wavefront_params"]

            # Add the starting zernikes back into the result
            zkSum = zkFit + np.nanmean([zkStartI1, zkStartI2], axis=0)

            # Flag that we didn't hit GalSimFFTSizeError
            galSimFFTSizeError = False

            # Compute the model images
            modelImages = model.model(**params)

            # Calculate chi-square
            # This reduced chi-square is usually much higher
            # than one. Not unexpected because residuals are significantly
            # correlated. Where one pixel is high, very likely the neighboring
            # pixels are also high. Still useful as an indicator
            # of relative fit quality between sources.
            chi = np.array(model.chi(result["x"], imgs, skyLevels))
            chi_sq = np.sum(chi**2) / (len(chi) - len(result["x"]))
            self.log.info("Chi-square: %.2f", chi_sq)
            exception_status = ""

        # Sometimes this happens with Danish :(
        except (GalSimFFTSizeError, ValueError) as e:
            if isinstance(e, GalSimFFTSizeError):
                msg = "GalSimFFTSizeError occurred."
            elif "zero-size array" in str(e):
                msg = "Empty optical kernel — aberrations pushed rays out of pupil."
            elif "Initial guess is outside of provided bounds" in str(e):
                msg = "Initial guess outside bounds (likely negative flux after background subtraction)."
            elif "cannot convert float NaN to integer" in str(e):
                msg = "NaN encountered in conversion."
            elif "must not contain infs or NaNs" in str(e):
                msg = "NaN/Inf in Jacobian (likely from negative-flux image)."
            elif "Non-positive image flux" in str(e):
                msg = str(e)
            else:
                raise
            self.log.warning("Returning nans for fit due to %s", msg)
            exception_status = str(e)
            # Fill dummy objects
            result = dict()
            fwhm = np.nan
            Ixx = np.nan
            Iyy = np.nan
            Ixy = np.nan
            dxs = np.full(2, np.nan)
            dys = np.full(2, np.nan)
            fluxes = np.full(2, np.nan)
            chi_sq = np.nan
            bkgs = ((), ())
            zkFit = np.full_like(zkStartI1, np.nan)
            zkSum = np.full_like(zkStartI1, np.nan)
            modelImages = np.full_like(imgs, np.nan)

            # Flag the error
            galSimFFTSizeError = True

        if saveHistory:
            # Save the history
            hist = {}
            hist[I1.defocalType.value] = {
                "image": imgs[0].copy(),
                "variance": skyLevels[0],
                "nollIndices": nollIndices.copy(),
                "zkStart": zkStartI1.copy(),
                "lstsqResult": result,
                "zkFit": zkFit.copy(),
                "zkSum": zkSum.copy(),
                "model": modelImages[0],
                "GalSimFFTSizeError": galSimFFTSizeError,
            }
            if I2 is not None and zkStartI2 is not None:
                hist[I2.defocalType.value] = {
                    "image": imgs[1].copy(),
                    "variance": skyLevels[1],
                    "nollIndices": nollIndices.copy(),
                    "zkStart": zkStartI2.copy(),
                    "lstsqResult": result,
                    "zkFit": zkFit.copy(),
                    "zkSum": zkSum.copy(),
                    "model": modelImages[1],
                    "GalSimFFTSizeError": galSimFFTSizeError,
                }

        else:
            hist = {}

        # Save model scalars
        zkMeta = {
            "fwhm": fwhm,
            "Ixx": Ixx,
            "Iyy": Iyy,
            "Ixy": Ixy,
            "model_dx": dxs,
            "model_dy": dys,
            "chi_square": chi_sq,
            "model_flux": fluxes,
            "model_bkg": bkgs,
            "exception_status": exception_status,
            "model_img": modelImages,
            "binning": self.binning,
            "algo": WfAlgorithmName.Danish.value,
        }

        # Save scalar metadata from least_squares
        for key in ["cost", "optimality", "nfev", "njev", "status", "success"]:
            zkMeta[f"lstsq_{key}"] = result.get(key, None)

        # If least_squares failed, mark fit as unsuccessful
        # This includes reaching the maximum number of function evaluations
        zkMeta["fit_success"] = (zkMeta["lstsq_success"] or 0) > 0

        return zkSum, hist, zkMeta

    def _estimateZk(
        self,
        I1: Image,
        I2: Image | None,
        zkStartI1: np.ndarray,
        zkStartI2: np.ndarray | None,
        nollIndices: np.ndarray,
        instrument: Instrument,
        saveHistory: bool,
        obs: ObservingConditions | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Return the wavefront Zernike coefficients in meters.

        Parameters
        ----------
        I1 : Image
            An Image object containing an intra- or extra-focal donut image.
        I2 : Image or None
            A second image, on the opposite side of focus from I1. Can be None.
        zkStartI1 : np.ndarray
            The starting Zernikes for I1 (in meters, for Noll indices >= 4)
        zkStartI2 : np.ndarray or None
            The starting Zernikes for I2 (in meters, for Noll indices >= 4)
        nollIndices : np.ndarray
            Noll indices for which you wish to estimate Zernike coefficients.
        instrument : Instrument
            The Instrument object associated with the DonutStamps.
        saveHistory : bool
            Whether to save the algorithm history in the self.history
            attribute. If True, then self.history contains information
            about the most recent time the algorithm was run.
        obs : ObservingConditions or None, optional
            Per-observation telescope pointing state. The rotator angle is
            used for spider shadow modeling; the altitude is used to compute
            airmass for the AOI throughput correction. (the default is None)

        Returns
        -------
        np.ndarray
            Zernike coefficients for the provided Noll indices, estimated from
            the images, in meters.
        dict
            Output from the danish algorithm to pass on as metadata.
        """
        rtp = obs.rtp if obs is not None else None
        altitude = obs.altitude if obs is not None else None
        if rtp is not None and self.modelSpiderShadows:
            rtp = rtp.wrap_at("180d").to_value("degree")
            self.log.info("Using RTP angle %s deg.", rtp)
        else:
            rtp = None
        # Determine AOI throughput correction parameters
        bandpass_filter = None
        airmass = 1.2  # default if no altitude provided.
        if self.doAoiThroughput:
            band = I1.bandLabel.value
            if band in ("u", "g", "r", "i", "z", "y"):
                bandpass_filter = band
            else:
                self.log.warning(
                    "Bandpass '%s' not supported for AOI throughput correction; skipping.",
                    band,
                )
            if altitude is not None:
                raw_airmass = 1.0 / np.sin(altitude.rad)
                airmass = float(np.clip(round(raw_airmass, 1), 1.0, 2.5))

        # Create the loss function (requires danish v1.1)
        loss_fn = None
        if self.systematicLossAlpha != 0:
            loss_fn = danish.systematic_loss(self.systematicLossAlpha)

        # Create the Danish donut factory
        factory_kwargs: dict = {}
        if self.doAoiThroughput:
            factory_kwargs["bandpass_filter"] = bandpass_filter
            factory_kwargs["airmass"] = airmass
        if self.triangleMode:
            factory_class = danish.DonutTriangleFactory
        else:
            factory_class = danish.DonutFactory
        factory = factory_class(
            R_outer=instrument.radius,
            R_inner=instrument.radius * instrument.obscuration,
            mask_params=instrument.maskParams,
            focal_length=instrument.focalLength,
            pixel_scale=instrument.pixelSize * self.binning,
            spider_angle=rtp,
            **factory_kwargs,
        )

        if I2 is None or not self.jointFitPair:
            # Create an empty history
            hist = {}

            # Estimate for I1
            zk1, hist[I1.defocalType.value], zk1Meta = self._estimateSingleZk(
                I1,
                zkStartI1,
                nollIndices,
                instrument,
                factory,
                saveHistory,
                loss_fn,
            )

            if I2 is not None:
                # If I2 provided, estimate for that donut as well
                zk2, hist[I2.defocalType.value], zk2Meta = self._estimateSingleZk(
                    I2,
                    zkStartI2,
                    nollIndices,
                    instrument,
                    factory,
                    saveHistory,
                    loss_fn,
                )

                # Average the Zernikes
                zk = np.mean([zk1, zk2], axis=0)
                zkMeta = {
                    "fwhm": np.mean([zk1Meta["fwhm"], zk2Meta["fwhm"]]),
                    "Ixx": np.mean([zk1Meta["Ixx"], zk2Meta["Ixx"]]),
                    "Iyy": np.mean([zk1Meta["Iyy"], zk2Meta["Iyy"]]),
                    "Ixy": np.mean([zk1Meta["Ixy"], zk2Meta["Ixy"]]),
                }
            else:
                zk = zk1
                zkMeta = zk1Meta

            hist["zk"] = zk

        else:
            zk, hist, zkMeta = self._estimatePairZk(
                I1,
                I2,
                zkStartI1,
                zkStartI2,
                nollIndices,
                instrument,
                factory,
                saveHistory,
                loss_fn,
            )

        if saveHistory:
            self._history = hist

        return zk, zkMeta
