.. py:currentmodule:: lsst.ts.wep

.. _lsst.ts.wep-version_history:

##################
Version History
##################

.. WARNING: DO NOT MANUALLY EDIT THIS FILE.

   Release notes are now managed using towncrier.
   The following comment marks the start of the automatically managed content.
   For help in how to create the "news fragments" see the README page in the
   doc directory.

   Do not remove the following comment line.

.. towncrier release notes start

v18.2.1 (2026-12-14)
====================

Performance Enhancement
-----------------------

- Use DonutDetectDiameterTask instead of DonutSizeCorrelator to estimate
  donut_radius in addVisitInfoToCatTable, roughly halving its runtime. (`OBS-2025 <https://rubinobs.atlassian.net//browse/OBS-2025>`_)


v18.2.0 (2026-12-10)
====================

New Features
------------

- - Matched the blitz WCS refit against ``DonutDetectDiameterTask``'s quality-cut peaks with a
    four-point pinwheel, and rejected a refit whose pixel scale or anisotropy drifts from the camera
    model, taking corner-mode refit failures from 4.1% to 0.3% of detector-visits. (`DM-57425 <https://rubinobs.atlassian.net//browse/DM-57425>`_)


Bug Fixes
---------

- Fixes a np.rad2deg(None) bug in blitz FAM when the spider is not modeled. (`DM-57406 <https://rubinobs.atlassian.net//browse/DM-57406>`_)
- Fixed ``CalcZernikesTask.empty`` so the ``average`` row of the Zernike
  table is always marked ``used=False``, including the all-donuts-fail
  path where an existing table is passed through. This keeps the
  invariant that an all-NaN average row is never flagged as ``used``, so
  downstream consumers (e.g. MTAOS) can reject it via the flag rather
  than inspecting the coefficient values. (`RSO-1195 <https://rubinobs.atlassian.net//browse/RSO-1195>`_)


Performance Enhancement
-----------------------

- Reconfigure blitz ISR config to take the new fast path. (`DM-57405 <https://rubinobs.atlassian.net//browse/DM-57405>`_)
- Write the corner-mode Zernikes before drawing the diagnostic plots, so the AOS closed loop no longer waits for the plots.
  Speed up building the Zernike tables, partly in the shared combine tasks, so CalcZernikesTask benefits too. (`DM-57420 <https://rubinobs.atlassian.net//browse/DM-57420>`_)


v18.1.0 (2026-12-01)
====================

New Features
------------

- Add a ``doRubinTVUpload`` config field to ``DonutBlitzPlotTask``, which uploads the three
  blitz diagnostic figures to RubinTV in addition to writing them to the butler.

  The upload happens in ``putPlots``, the single writer both entry points already share, so
  a figure is published identically whether it was drawn standalone or as a subtask of
  ``DonutBlitzCornerTask``. Uploading had to live here rather than in donut_viz because the
  ``Plot`` storage class is write-only -- the figures cannot be read back out of the butler
  to be uploaded by a later task.

  The plot names are the ones donut_viz' non-blitz tasks already publish under
  (``fp_donut_gallery``, ``donut_fits``, ``fp_selection_plot``), following the existing
  convention that one view gets one stable RubinTV entry whichever pipeline produced it.

  ``rubintv_production`` is imported softly and the field defaults off, so ts_wep still
  imports and tests where RubinTV is not deployed; enabling the field without that package
  raises at construction rather than failing mid-run. An upload that fails is logged and
  swallowed -- the butler write has already happened by then, and the Zernikes are the point
  of the run. Note the field is a no-op unless ``savePlots`` is also on, since that is what
  decides whether a figure is built at all. (`RSO-1059 <https://rubinobs.atlassian.net//browse/RSO-1059>`_)


v18.0.0 (2026-11-30)
====================

New Features
------------

- Adds the blitz subpackage to ts.wep.  The blitz approach is to take raw exposures to Zernikes in a single task (with many subtasks).  Both corner mode and full-array mode are implemented.
  Speeds up the existing DonutSourceSelectorTask from ~1s to ~20ms.
  Adds the DonutDetectDiameterTask riffing off an idea from Craig Lage, but optimized for speed.
  Adds blitz plotting code. (`RSO-971 <https://rubinobs.atlassian.net//browse/RSO-971>`_)


v17.15.1 (2026-10-19)
=====================

Bug Fixes
---------

- Fixed runQuantum in calcZernikesUnpairedTask to run on a single detector in which there will not be a list of intrinsicZernikes inputs, only a single object. (`RSO-1107 <https://rubinobs.atlassian.net//browse/RSO-1107>`_)
- Propagate the ``MAG`` metadata through ``DonutStampSelectorTask`` so that the ``intra_mag`` and ``extra_mag`` columns of the Zernike table produced by ``CalcZernikesTask`` are populated instead of being filled with NaNs. (`RSO-1110 <https://rubinobs.atlassian.net//browse/RSO-1110>`_)


v17.15.0 (2026-10-14)
=====================

New Features
------------

- Added provenance information for intrinsic Zernikes calibration dataset into zernikes tables metadata. (`RSO-828 <https://rubinobs.atlassian.net//browse/RSO-828>`_)


Bug Fixes
---------

- Handle per-donut Zernike estimation failures without crashing the whole task.
  When ``estimateZk`` raises for a single donut (or donut pair), e.g. a batoid "failed rays" error, the failure is now logged with a traceback and that donut returns NaN Zernikes flagged with ``fit_success=False`` so it is dropped downstream, rather than aborting estimation for every donut in the exposure.
  Per-donut metadata dicts are now collated by taking the union of their keys (filling missing values, defaulting ``fit_success`` to ``True``) so that successful and failed donuts, which report different keys, stay aligned in the output metadata.
  The post-estimation processing (masking fit failures, combining Zernikes, blur clipping, and building the output struct) is consolidated into a shared ``CalcZernikesTask._finalizeZernikes`` method used by both ``CalcZernikesTask`` and ``CalcZernikesUnpairedTask``, which also enables blur clipping for the unpaired task. (`RSO-945 <https://rubinobs.atlassian.net//browse/RSO-945>`_)


Other Changes and Additions
---------------------------

- Cleaned up mypy errors that appear on USDF. (`RSO-529 <https://rubinobs.atlassian.net//browse/RSO-529>`_)


v17.14.2 (2026-10-06)
=====================

Bug Fixes
---------

- Fix ``CalcZernikesNeuralTask.empty()`` after RSO-663: ``initZkTable()`` now always includes an average row, so assigning ``ood_score = []`` raised ``ValueError: Inconsistent data column lengths`` whenever TARTS detected donuts but could not produce usable Zernikes (or found none). Empty outputs now use a length-1 NaN OOD column and mark the average row unused, matching Danish empty-table behavior. (`DM-55506 <https://rubinobs.atlassian.net//browse/DM-55506>`_)
- `GenerateDonutDirectDetectTask` now returns an empty donut catalog for exposures in which more than `maxSaturatedFraction` (default 0.5) of the pixels are saturated, instead of failing in background subtraction with `No valid points to fit. Variance is likely zero`. Fully saturated in-focus acquisition frames (e.g. taken with the dome lights on) otherwise take the whole visit's `cutOutDonutsCwfsPairTask` / `calcZernikesTask` quanta down with them. (`RSO-1001 <https://rubinobs.atlassian.net//browse/RSO-1001>`_)


v17.14.1 (2026-09-28)
=====================

Bug Fixes
---------

- Fixed ``ExposurePairer`` rejecting pairs across a 360 -> 0 degree rollover of the rotator angle. The rotation-threshold check now uses the shortest-arc difference; LATISS headers can report ``boresightRotAngle`` of 360.000 on one exposure of a CWFS pair and 0.000 on the next, which the unwrapped difference read as a 360 degree change. (`RSO-957 <https://rubinobs.atlassian.net//browse/RSO-957>`_)


v17.14.0 (2026-09-23)
=====================

New Features
------------

- Added a new ``maskParamsFile`` field to ``Instrument`` which names a mask parameter file shipped in danish's data directory; when set, and no explicit ``maskParams`` are provided, ``Instrument.maskParams`` is loaded from that file via danish.
  The instrument policy YAMLs (``LsstCam.yaml``, ``ComCam.yaml``, and ``AuxTel.yaml``) still pin their mask parameters inline to preserve the legacy pupil mask model and keep wep estimation output unchanged; each carries a commented-out ``maskParamsFile`` line documenting the danish file to switch to once the updated danish mask models become the default (at which point the inline ``maskParams`` blocks should be removed). (`RSO-856 <https://rubinobs.atlassian.net//browse/RSO-856>`_)


v17.13.0 (2026-09-18)
=====================

New Features
------------

- Added model checksum verification and provenance for the AiDonut and TARTS Zernike estimators. AiDonut gains a `modelSha256` config field and TARTS gains per-file `wavenetSha256`/`alignetSha256`/`aggregatornetSha256`/`oodModelSha256` fields, each verified against the model file before it is loaded (catching wrong versions and unfetched git-lfs pointer stubs). Both tasks record the loaded model checksums in the task metadata (`modelChecksums`) so an on-sky run can be traced back to the exact model version via the ts_aos_ai `model_history.yaml` ledger. (`RSO-821 <https://rubinobs.atlassian.net//browse/RSO-821>`_)


v17.12.1 (2026-09-18)
=====================

Other Changes and Additions
---------------------------

- Override exposure pairer rotation threshold. (`RSO-944 <https://rubinobs.atlassian.net//browse/RSO-944>`_)


v17.12.0 (2026-09-17)
=====================

New Features
------------

- Added ``LatissMonolithTask``, a self-contained LATISS wavefront estimation task that runs ``IsrTaskLSST``, ``QuickFrameMeasurementTask``, ``CutOutDonutsScienceSensorTask`` and ``EstimateZernikesDanishTask`` in a single quantum per CWFS pair, keyed on the extra-focal visit. The intra-focal raw is attached to that quantum at graph-build time by ``adjust_all_quanta``, so a data query naming both exposures of the pair is all that is needed.

  LATISS alignment sequence utilizes one bright donut per exposure near the boresight, which requires custom settings for ts_wep; the Zernike fit uses Danish.

  A LATISS-specific step before the fit is peak normalization of the stamps, since Danish's flux and sky-level parameters are scale dependent.

  The task exposes the Danish reduced chi-square, fitted ``fwhm``, ``nfev`` and ``fit_success`` as output columns, with an optional ``maxChiSquare`` cut, since with a single pair per visit there is nothing to sigma-clip against. (`RSO-873 <https://rubinobs.atlassian.net//browse/RSO-873>`_)


v17.11.0 (2026-09-15)
=====================

Bug Fixes
---------

- Replaced deprecated np.in1d with np.isin in tests/task/test_cutOutDonutScienceSensorTask.py.
  Updated testCutoutsFamPipeline.yaml so test works with --skip-pretest option. (`RSO-925 <https://rubinobs.atlassian.net//browse/RSO-925>`_)


Performance Enhancement
-----------------------

- Removed the `lookupStaticCalibrations` lookup function from the `camera` prerequisite input of `CutOutDonutsBaseTask` and `GenerateDonutDirectDetectTask`, and the resulting `fgcmcal` dependency. The lookup function was a 2022 workaround for a butler limitation that no longer exists; it forced the quantum-graph builder to resolve `camera` with one registry query per quantum instead of a single bulk query, which dominated graph-building time for large runs (~7 of ~11 hours for a 343k-quantum LSSTCam CWFS graph; 215 s to 99 s for 200 visits). Resolved camera datasets are unchanged. (`RSO-941 <https://rubinobs.atlassian.net//browse/RSO-941>`_)


v17.10.0 (2026-09-04)
=====================

New Features
------------

- Added reassignCwfsCutoutsFamTask to enable wavefront estimation on wavefront sensors in pairs of images taken with FAM mode. (`RSO-596 <https://rubinobs.atlassian.net//browse/RSO-596>`_)


Bug Fixes
---------

- Made ``getModulePath`` fall back to the package's on-disk location when ts_wep is not set up with EUPS. This allows ts_wep to be imported in non-EUPS environments (e.g. plain pip installs and downstream documentation builds such as donut_viz) without raising ``LookupError: Package ts_wep not found``.
  Also updated ts_wep documentation files that were outdated and not completing the documentation build step in Jenkins CI. (`RSO-904 <https://rubinobs.atlassian.net//browse/RSO-904>`_)


v17.9.1 (2026-09-02)
====================

Documentation
-------------

- Updated license headers with added ``insert-license`` hook. Compatible with v0.10.2 of ts_pre_commit_conf. (`RSO-903 <https://rubinobs.atlassian.net//browse/RSO-903>`_)


v17.9.0 (2026-08-10)
====================

New Features
------------

- Added support for offsetting multiple optics in the Batoid model.
  ``batoidOffsetOptic`` and ``batoidOffsetValue`` now accept lists, and a new ``LsstFamCamWavefront`` instrument models Full Array Mode with independent camera and detector pistons. (`RSO-810 <https://rubinobs.atlassian.net//browse/RSO-810>`_)


v17.8.1 (2026-08-07)
====================

Bug Fixes
---------

- Fixed zernike table behavior so the average row is now correctly marked as unused, with a regression test added to guard against the copy-versus-view assignment trap. (`RSO-864 <https://rubinobs.atlassian.net//browse/RSO-864>`_)


v17.8.0 (2026-07-22)
===================

New Features
------------

- Add binning into zernikes table metadata.
  Add wavefront algorithm name into zernikes table metadata. (`RSO-826 <https://rubinobs.atlassian.net//browse/RSO-826>`_)


v17.7.0 (2026-07-07)
===================

New Features
------------

- Added rotTelPos information into call for getIntrinsicZernikes in CalcZernikesTask. (`DM-55391 <https://rubinobs.atlassian.net//browse/DM-55391>`_)
- Added model images to always be included in zernikes table metadata for danish estimates. (`RSO-800 <https://rubinobs.atlassian.net//browse/RSO-800>`_)


v17.6.1 (2026-06-23)
====================

Bug Fixes
---------

- Changed calcZernikesTask so that empty zernike tables still have an average row with nans. (`RSO-663 <https://rubinobs.atlassian.net//browse/RSO-663>`_)


v17.6.0 (2026-06-19)
====================

New Features
------------

- Added cut on recenter distance flags in donutStampSelectorTask. (`RSO-611 <https://rubinobs.atlassian.net//browse/RSO-611>`_)
- Added configuration settings for triangle mode in danish enabled by update to danish v1.2. (`RSO-655 <https://rubinobs.atlassian.net//browse/RSO-655>`_)


Bug Fixes
---------

- Keep calcZernikesNeuralTask zernikes table in CCS to match Danish and avoid double rotation in donut_viz. (`DM-55218 <https://rubinobs.atlassian.net//browse/DM-55218>`_)
- Fixed issues with calibration intrinsics when running the unpaired danish pipeline. (`RSO-660 <https://rubinobs.atlassian.net//browse/RSO-660>`_)


v17.5.0 (2026-06-11)
====================

Bug Fixes
---------

- Guard donutCorrelator when entire image is masked. (`DM-54890 <https://rubinobs.atlassian.net//browse/DM-54890>`_)


v17.4.0 (2026-06-04)
====================

New Features
------------

- ``CalcZernikesTask`` and ``CalcZernikesUnpairedTask`` now consume the ``IntrinsicZernikes`` calibration from ``lsst.ip.isr`` instead of an ad hoc ``intrinsic_aberrations_temp`` astropy table. The corresponding prerequisite connection is renamed to ``intrinsicZernikes`` with storage class ``IsrCalib`` and ``isCalibration=True``, and the in-task interpolator is delegated to ``IntrinsicZernikes.getIntrinsicZernikes``.
  Added the ``ingestIntrinsicZernikes`` command-line tool. It reads ``intrinsic_aberrations_temp`` astropy tables from an existing butler collection (default ``LSSTCam/aos/intrinsic``), converts each into an ``lsst.ip.isr.IntrinsicZernikes`` calibration, puts them into a RUN collection, and optionally certifies them into a CALIBRATION collection with ``--certify-into``. The output dataset type ``intrinsicZernikes`` is registered as a calibration (storage class ``IsrCalib``) on first use. (`DM-55046 <https://rubinobs.atlassian.net//browse/DM-55046>`_)


v17.3.0 (2026-05-27)
====================

New Features
------------

- ``EstimateZernikesBaseTask`` now has a ``timeout`` config field (default 600 s) that limits the multiprocessing pool during Zernike estimation. If the timeout is exceeded, an error is logged and an empty results list is returned. (`DM-54920 <https://rubinobs.atlassian.net//browse/DM-54920>`_)


Bug Fixes
---------

- Prevent danish from returning ValueError for negative flux, instead return NaN Zernikes if sum(img) <= 0 after background subtraction. (`DM-54784 <https://rubinobs.atlassian.net//browse/DM-54784>`_)
- Added blur_clipped metadata entry when all donuts have fit failures. (`RSO-562 <https://rubinobs.atlassian.net//browse/RSO-562>`_)


Other Changes and Additions
---------------------------

- The pre-test Butler pipeline now runs automatically when pipeline integration tests are collected, rather than being forced on every ``pytest`` invocation via ``addopts``.
  Tests requiring the pipeline are marked with ``pytest.mark.pipeline``.
  Use ``-m "not pipeline"`` to exclude them and skip the pipeline setup entirely. (`DM-54980 <https://rubinobs.atlassian.net//browse/DM-54980>`_)


v17.2.0 (2026-05-13)
====================

New Features
------------

- Add support for danish v1.1 features:

  - Add `systematicLossAlpha` configuration option to `DanishAlgorithm` to enable a robust systematic loss function during fitting.
  - Add `doAoiThroughput` configuration option to `DanishAlgorithm` to enable angle-of-incidence throughput corrections.
  - Add `ObservingConditions` dataclass to bundle per-observation metadata (rotator angle, altitude) into a single object passed through the estimation call chain. (`DM-54906 <https://rubinobs.atlassian.net//browse/DM-54906>`_)


v17.1.0 (2026-05-08)
====================

New Features
------------

- Add ability to run pipelines on science sensors in unpaired mode. (`DM-53676 <https://rubinobs.atlassian.net//browse/DM-53676>`_)


v17.0.0 (2026-05-04)
====================

New Features
------------

- Added uncertainty-weighted averaging of Zernike predictions in AiDonutAlgorithm.
  When the model returns per-prediction error estimates, predictions with lower
  estimated error receive higher weight via softmax weighting with a configurable
  temperature parameter.
  **Breaking change:** ``AiDonutAlgorithm`` now interprets a 2-tuple model
  output as ``(zk, zkScore)`` instead of ``(zk, fwhm)``. Models that
  previously returned ``(zk, fwhm)`` must be updated to return either
  ``zk`` alone or the 3-tuple ``(zk, zkScore, fwhm)``.
- Updated to be compatible with danish v1.0.0. (`DM-54280 <https://rubinobs.atlassian.net//browse/DM-54280>`_)


Bug Fixes
---------

- Fixed bug in intrinsic interpolation (by removing RegularGridInterpolator) in which results depended on the order in which the points were stored in the intrinsic tables.
- Updated neural Zernike table population in ``CalcZernikesNeuralTask`` to
  store deviation/intrinsic/total values consistently from TARTS internal data.
  Also applies CCS-to-OCS conversion before writing OPD table columns. (`DM-54583 <https://rubinobs.atlassian.net//browse/DM-54583>`_)
- Fixed bounds violation crash in _estimatePairZk and added diagnostics to danish. (`DM-54694 <https://rubinobs.atlassian.net//browse/DM-54694>`_)


Performance Enhancement
-----------------------

- Update prepDanish background noise (skyLevel) computation. (`RSO-246 <https://rubinobs.atlassian.net//browse/RSO-246>`_)


v16.9.0 (2026-03-26)
====================

New Features
------------

- Make reassignCwfsCutoutsTask not reassign cutouts to extra-focal CWFS detectors when run by RA in the custom Quantum Graph Builder scenario. (`DM-53578 <https://rubinobs.atlassian.net//browse/DM-53578>`_)
- Upgraded AiDonut to return the estimated donut blur, but remain backwards-compatible with old models that do not estimate donut blur. (`DM-54405 <https://rubinobs.atlassian.net//browse/DM-54405>`_)


v16.8.0 (2026-03-16)
====================

New Features
------------

- Update generateDonutCatalogWcsTask with reference filter options already available in refitWcs version.
  Minor update to donutSizeCorrelator to use copy of input images in order to not change the input image when running. (`DM-53904 <https://rubinobs.atlassian.net//browse/DM-53904>`_)
- Add ability to reselect direct detect catalog in cases of wcs fit failure to match the desired configuration of the wcs catalogs.
  This lets us specify permissive boundaries in our direct detect catalog to get more sources for matching to the WCS and then if needed restrict things like field distance in the final catalog if the direct detect catalog gets passed on instead of a WCS-based catalog. (`DM-54201 <https://rubinobs.atlassian.net//browse/DM-54201>`_)


v16.7.0 (2026-02-18)
====================

New Features
------------

- Add Donut Blur FWHM clipping in calcZernikes results. (`DM-53585 <https://rubinobs.atlassian.net//browse/DM-53585>`_)


Bug Fixes
---------

- before the changes aiDonut will always default to intra because without .value it was never True (`patch <https://github.com/lsst-ts/ts_wep/pull/67>`_)
- Add ``_clipDonutCatalogToDetector`` to filter donuts outside the detector bounding box on all code paths.
  Fix early-return paths missing detector name column and visit info metadata. (`DM-54173 <https://rubinobs.atlassian.net//browse/DM-54173>`_)


v16.6.0 (2026-01-28)
====================

New Features
------------

- Add fit failure metadata for danish. Look for fit failures in the estimate Zernikes methods and reject those donuts from the averaging if found. (`DM-53906 <https://rubinobs.atlassian.net//browse/DM-53906>`_)


Bug Fixes
---------

- Add doCentroidErrorLimit=False to refitWcs defaults to get catalogs to pass through initial filtering in astrometry source selection. (`DM-53585 <https://rubinobs.atlassian.net//browse/DM-53585>`_)
- Changed donutQuickMeasurementTask to use fft for correlation in scipy.signal.correlate. Added logging to generateDonutDirectTask and donutQuickMeasurementTask. (`DM-53827 <https://rubinobs.atlassian.net//browse/DM-53827>`_)


Documentation
-------------

- Add additional logging statements in routines related to Zernike estimation including output from inside scipy.optimize.least_squares. (`DM-53756 <https://rubinobs.atlassian.net//browse/DM-53756>`_)


Other Changes and Additions
---------------------------

- Add donut_id generated during the creation of donut table. (`DM-52459 <https://rubinobs.atlassian.net//browse/DM-52459>`_)


v16.5.0 (2025-12-16)
====================

New Features
------------

- Correctly handling FAM by shifting entire camera in batoid model. (`DM-53134 <https://rubinobs.atlassian.net//browse/DM-53134>`_)


Bug Fixes
---------

- Fixed bug with intrinsics in unpaired Zernike calculation task. (`DM-53632 <https://rubinobs.atlassian.net//browse/DM-53632>`_)


16.4.0 (2025-12-09)
===================

New Features
------------

- Included all scalar metadata returned by `scipy.optimize.least_squares` to the metadata returned by Danish (`DM-53552 <https://rubinobs.atlassian.net//browse/DM-53552>`_)


Bug Fixes
---------

- * Simplify CalcZernikesNeuralTask `_updateAverageRowWithAggregatedZernikes()` to
    query average row by label instead of assuming index position for better
    robustness.
  * Fix CalcZernikesNeuralTask to correctly handle 2D `aggregatedZernikes` array
    from TARTS by extracting the first row.
  * Set intrinsic and deviation columns to NaN for all rows in neural task output
    since the neural task does not use intrinsic Zernike tables. (`DM-53473 <https://rubinobs.atlassian.net//browse/DM-53473>`_)


Other Changes and Additions
---------------------------

- Run with new ruff settings from ts_pre_commit_conf. (`DM-53557 <https://rubinobs.atlassian.net//browse/DM-53557>`_)


v16.3.0 (2025-12-02)
====================

Documentation
-------------

- - Changed version history to use towncrier.
  - Added README in doc/news to explain new documentation workflow. (`DM-53241 <https://rubinobs.atlassian.net//browse/DM-53241>`_)


.. _lsst.ts.wep-16.2.0:

-------------
16.2.0
-------------

* Fix CalcZernikesNeuralTask to handle missing intrinsic maps by overriding
  `_unpackStampData()` method to return NaN for intrinsic values (neural task
  does not use intrinsic Zernike tables).
* Fix CalcZernikesNeuralTask `createZkTable()` call to remove unsupported
  `zkCoeffCombined` argument that was causing TypeError in production pipelines.

.. _lsst.ts.wep-16.1.1:

-------------
16.1.1
-------------

* To ensure bakcwards compatibility with DM stack < w_2025_43 remove the change in 16.0.1 update for centroid error limit and only add it in test pipeline as an additional config.

.. _lsst.ts.wep-16.1.0:

-------------
16.1.0
-------------

* Change default estimateZernikesTask in CalcZernikesTask to Danish.

.. _lsst.ts.wep-16.0.2:

-------------
16.0.2
-------------

* Change intrinsic map interpolation to LinearNDInterpolator when handling irregular grid of intrinsic Zernike measurements that appear due to vignetting in the model that creates the maps.
* Add small test for intrinsic map creation in test_calcZernikesDanishTaskCwfs.py.

.. _lsst.ts.wep-16.0.1:

-------------
16.0.1
-------------

* Update astromTask defaults inside refitWcsTask to turn off new default centroid error limit added in DM stack w_2025_46.

.. _lsst.ts.wep-16.0.0:

-------------
16.0.0
-------------

* Added intrinsic tables to CalcZernikesTask. Intrinsics and wavefront deviations are now saved in the Zernikes table.
* CombineZernikesTask now operates on the Zernikes table, rather than on the old arrays.

.. _lsst.ts.wep-15.1.0:

-------------
15.1.0
-------------

* Add CalcZernikesNeuralTask for neural network-based Zernike estimation using TARTS
  (Triple-stage Alignment and Reconstruction using Transformer Systems for Active Optics).
* Add new config option `oodModelPath` to pass an Out of Distribution (OOD) model directory to TARTS
  (forwarded as `ood_model_path` to NeuralActiveOpticsSys).
* Add per-donut `ood_score` column to the `zernikes` table when available from
  TARTS; falls back to NaN when the OOD model is not loaded or the score is
  missing.

.. _lsst.ts.wep-15.0.2:

-------------
15.0.2
-------------

* Add model parameters to metadata in Danish estimator outputs.

.. _lsst.ts.wep-15.0.1:

-------------
15.0.1
-------------

* Fix donut mask selection in calculateSN of cutOutDonutsBase.

.. _lsst.ts.wep-15.0.0:

-------------
15.0.0
-------------

* Fix CalcZernikesUnpairedTask to handle new `numCores` parameter in estimateZernikes.
* Redefine Unpaired tasks to run on each detector independently.
* Remove cutOutDonutsUnpairedTask since it replicates code in cutOutDonutsCwfsTask.

.. _lsst.ts.wep-14.17.2:

-------------
 14.17.2
-------------

* Run ruff format after upgrade in lsst-ts/ts_pre_commit_conf.

.. _lsst.ts.wep-14.17.1:

-------------
 14.17.1
-------------

* Fix mypy issues in image.py and plotUtils.py

.. _lsst.ts.wep-14.17.0:

-------------
 14.17.0
-------------

* Add AiDonutAlgorithm for wavefront estimation using a PyTorch model.
* Add EstimateZernikesAiDonutTask to use AiDonutAlgorithm.

.. _lsst.ts.wep-14.16.1:

-------------
 14.16.1
-------------

* Fix missing logic in generateDonutFromRefitWcsTask that caused failures when scatter in WCS fit was too large.
* Return original post_isr_image with new WCS if WCS fit successful.

.. _lsst.ts.wep-14.16.0:

-------------
 14.16.0
-------------

* Add DonutSizeCorrelator to measure donut diameters at the exposure level.
* Updated handling of radius information to donut stamps metadata, and donut quality table.

.. _lsst.ts.wep-14.15.0:

-------------
 14.15.0
-------------

* Add background subtraction to generateDonutDirectDetectTask.

.. _lsst.ts.wep-14.14.1:

-------------
 14.14.1
-------------

* Add mypy as a dependency to ts_wep.

.. _lsst.ts.wep-14.14.0:

-------------
 14.14.0
-------------

* Mypy the entire ts_wep repository.

.. _lsst.ts.wep-14.13.1:

-------------
 14.13.1
-------------

* Minor changes to help danish run more robustly.

.. _lsst.ts.wep-14.13.0:

-------------
 14.13.0
-------------

* Fix fitDonutRadiusTask to use median of cuts at different angles.

.. _lsst.ts.wep-14.12.0:

-------------
 14.12.0
-------------

* Update default exposure connection to post_isr_image from postISRCCD in pipelines and tasks.

.. _lsst.ts.wep-14.11.0:

-------------
 14.11.0
-------------

* Fix behavior of calcZernikesTask when doDonutStampSelector is False.
* Add doSelection config to donutStampSelectorTaskConfig.

.. _lsst.ts.wep-14.10.1:

-------------
 14.10.1
-------------

* Fix adding new metadata in generateDonutFromRefitWcsTask
* Update cutOutDonutsBase test value due to ISR changes

.. _lsst.ts.wep-14.10.1:

-------------
 14.10.0
-------------

* Add donut radius fail flag to donut quality tables.

.. _lsst.ts.wep-14.10.0:

-------------
 14.10.0
-------------

* Add donut radius, left edge and right edge to metadata of donutStamps.
* Refactor fitDonutRadiusTask to be a regular task and take donutStamps as input.

.. _lsst.ts.wep-14.9.0:

-------------
 14.9.0
-------------

* Add metadata from estimator outputs to zernikes table metadata.

.. _lsst.ts.wep-14.8.0:

-------------
 14.8.0
-------------

* Change metadata in donut stamps to only accept one value of visit level metadata.
* Adjust metadata of other outputs.

.. _lsst.ts.wep-14.7.0:

-------------
 14.7.0
-------------

* Add global pytest pretests to run the CWFS and Science WEP pipelines only once before running the tests.

.. _lsst.ts.wep-14.6.0:

-------------
 14.6.0
-------------

* In CalcZernikeTask compute zernikes from donut radii fit if no donuts are good for zernikeEstimation.

.. _lsst.ts.wep-14.5.0:

-------------
 14.5.0
-------------

* Add CalcZernikesTask multiprocessing.

.. _lsst.ts.wep-14.4.1:

-------------
 14.4.1
-------------

* Fixed tests broken by last PR
* Updated linting to work with ts_pre_commit_conf v0.9.16.

.. _lsst.ts.wep-14.4.0:

-------------
 14.4.0
-------------

* Added selectWithMaxPowerGrad to DonutStampSelectorTask to reject galaxy-donuts.

.. _lsst.ts.wep-14.3.3:

-------------
 14.3.3
-------------

* Update .gitattributes to include all test data files.
* Revert ROTPA change in test data.

.. _lsst.ts.wep-14.3.2:

-------------
 14.3.2
-------------

* Update dataset type definitions for cutOutDonutsCwfsPairTask outputs in test butler.
* Move additional test butler files to git lfs.

.. _lsst.ts.wep-14.3.1:

-------------
 14.3.1
-------------

 * Fixed bugs associated with the defocal offset by removing functionality to infer defocal offsets from exposure metadata. Defocal offsets will now always use the value specified in the Instrument object used by the task.

.. _lsst.ts.wep-14.3.0:

-------------
14.3.0
-------------

* Remove unused test data from testData/gen3TestRepo.
* Remove old phosim data from testData.
* Gzip test data and unzip when actually running tests.

.. _lsst.ts.wep-14.2.1:

-------------
14.2.1
-------------

* Fix donutSourceSelector when no sources pass magnitude cut.
* Handle empty donutCatalogs with cutoutDonutsCwfsTask.
* Handle no donutStamps for one side of focus for fitDonutRadiusTask.

.. _lsst.ts.wep-14.2.0:

-------------
14.2.0
-------------

* Add fitDonutRadiusTask.
* Update ReassignCwfsCutoutsTask to work per detector pair instead of visit id.
* Update CutOutDonutsCwfsTask to output donutStampsOut per detector.

.. _lsst.ts.wep-14.1.2:

-------------
14.1.2
-------------

* Fix test data by adjusting ROTPA values in headers after DM-49838.
* Enforce additional possible single threading options.

.. _lsst.ts.wep-14.1.1:

-------------
14.1.1
-------------

* Move production pipelines to donut_viz to avoid circular imports.

.. _lsst.ts.wep-14.1.0:

-------------
14.1.0
-------------

* Fix hanging in Jenkins testing by easing convergence parameters in numpy optimization methods and specifying single threading.
* Update repository infrastructure to include pyproject.toml and setup.py in line with lsst-ts developer guide.
* Add test_utils.py for helpful functions that are used in unit tests.

.. _lsst.ts.wep-14.0.1:

-------------
14.0.1
-------------

* Update tests to be compatible with Python 3.12.

.. _lsst.ts.wep-14.0.0:

-------------
14.0.0
-------------

* Change CutOutDonutsCwfsTask to run on a single detector at a time.
* Add ReassignCwfsCutoutsTask to gather cwfs donutStamps and reassign pair of intra and extra-focal stamps to extra-focal ids.

.. _lsst.ts.wep-13.4.1:

-------------
13.4.1
-------------

* Cache Zernike bases to speed up TIE algorithm.

.. _lsst.ts.wep-13.4.0:

-------------
13.4.0
-------------

* Safeguard against edge donuts at detection stage with edgeMargin parameter.

.. _lsst.ts.wep-13.3.4:

-------------
13.3.4
-------------

* Speed up cutOutDonuts tasks.

.. _lsst.ts.wep-13.3.3:

-------------
13.3.3
-------------

* Clean up and reformat USDF pipelines.

.. _lsst.ts.wep-13.3.2:

-------------
13.3.2
-------------

* Fix generateDonutDirectDetect for null donut selection.

.. _lsst.ts.wep-13.3.1:

-------------
13.3.1
-------------

* Add isr configs back into default pipelines.

.. _lsst.ts.wep-13.3.0:

-------------
13.3.0
-------------

* Add donut quality tables to outputs even when there are no donuts that pass so that we can match it up to the donut stamps and understand rejections.
* Change default pipeline setting to false for rubinTV upload.

.. _lsst.ts.wep-13.2.0:

-------------
13.2.0
-------------

* Implemented joint-fitting of donut pairs with Danish.

.. _lsst.ts.wep-13.1.0:

-------------
13.1.0
-------------

* Set saveHistory=True and loosen convergence criteria in the Danish production pipeline
* Upgrades to the forward modeling util, including specifying flux ratios for blends, miscentering donuts, and simulating "flat" donuts without intensity patterns
* Fixed bug in forward modeling util when adding noise to large flux values

.. _lsst.ts.wep-13.0.4:

-------------
13.0.4
-------------

* Increased maxFracBadPixels in pipelines to 8 pixels per 200^2.
* Updated configs for TIE and Danish production pipelines to reflect current defaults

.. _lsst.ts.wep-13.0.3:

-------------
13.0.3
-------------

* Task plotPsfFromZern added in comCamRapidAnalysisPipeline and comCamRapidAnalysisDanishPipeline.

.. _lsst.ts.wep-13.0.2:

-------------
13.0.2
-------------

* Use _refresh_metadata in cutOutStamps function so DonutStamps have correct set of metadata when running cutOutDonuts tasks interactively.

.. _lsst.ts.wep-13.0.1:

-------------
13.0.1
-------------

* Reorganize pipelines and add daily processing and danish pipelines.

.. _lsst.ts.wep-13.0.0:

-------------
13.0.0
-------------

* enabled sparse Zernike estimation
* removed most jmax and return4Up configs in favor of nollIndices configs
* removed return4Up from estimator WfEstimator and WfAlgorithm
* added makeSparse and makeDense to Zernike utils

.. _lsst.ts.wep-12.7.0:

-------------
12.7.0
-------------

* Added requireConverge to TIE and defaulted to True in task
* Fixed bug with None types in EstimateZernikeTask metadata histories

.. _lsst.ts.wep-12.6.1:

-------------
12.6.2
-------------

* Update RA production pipeline to use group dimension in aggregate donut tables step.

.. _lsst.ts.wep-12.6.1:

-------------
12.6.1
-------------

* Added a unit test for specifying DonutStampSelector.config.maxSelect in a pipeline config yaml.

.. _lsst.ts.wep-12.6.0:

-------------
12.6.0
-------------

* Added maxSelect config to DonutStampSelector

.. _lsst.ts.wep-12.5.0:

-------------
12.5.0
-------------

* Enable CutOutDonutsScienceSensorTask to operate for a pair with same-sign focusZ.

.. _lsst.ts.wep-12.4.2:

-------------
12.4.2
-------------

* Increase stamp size in Rapid Analysis pipeline to avoid clipping donut edges.

.. _lsst.ts.wep-12.4.1:

-------------
12.4.1
-------------

* Fixed bug where CalcZernikesTask fails when the number of intra/extra stamps is not equal

.. _lsst.ts.wep-12.4.0:

-------------
12.4.0
-------------

* Added a threshold on fraction-of-bad-pixels to DonutStampSelectorTask
* Modified DonutStampSelectorTaskConfig so that, by default, selections are run on fraction-of-bad-pixels and signal-to-noise ratio.
* Modified CalcZernikesTask so that DonutStampSelectorTask is run by default
* Fixed bug where DM mask bits weren't persisting in DonutStamp

.. _lsst.ts.wep-12.3.0:

-------------
12.3.0
-------------

* Added CutOutDonutsUnpairedTask and CalcZernikesUnpairedTask

.. _lsst.ts.wep-12.2.0:

-------------
12.2.0
-------------

* Update pipelines to use zernikes table instead of separate raw, avg zernike arrays.
* Propogate visit info from donut table into donutStamps to avoid calling visitInfo from the butler.

.. _lsst.ts.wep-12.1.0:

-------------
12.1.0
-------------

* Change zernikes butler storage format to QTable.

.. _lsst.ts.wep-12.0.0:

-------------
12.0.0
-------------

* Change pandas.DataFrame outputs to Astropy Tables.

.. _lsst.ts.wep-11.5.2:

-------------
11.5.2
-------------

* Added a ComCamSim production pipeline for testing purposes.

.. _lsst.ts.wep-11.5.1:

-------------
11.5.1
-------------

* Fixed bug in donutSourceSelectorTask where the task set with maxBlended > 0 and sources with a number of overlapping donuts greater than maxBlended did not give correct blend centers in the final catalog.

.. _lsst.ts.wep-11.5.0:

-------------
11.5.0
-------------

* Add astropy table output to CalcZernikesTask.

.. _lsst.ts.wep-11.4.2:

-------------
11.4.2
-------------

* Add full comcam pipeline to pipelines folder including wep and donut_viz tasks.

.. _lsst.ts.wep-11.4.1:

-------------
11.4.1
-------------

* Fix treatment of binary dilation in calculateSN.
* Fix how calculateSN masks treat blended pixels.
* Make calculateSN formatting consistent with the rest of cutOutDonutsBaseTask.
* Add a test with a blended stamp for calculateSN.
* Make variance plane warning only appear once.
* Fix test values in test_donutStampSelectorTask due to changes to ISR in w_2024_38.

.. _lsst.ts.wep-11.4.0:

-------------
11.4.0
-------------

* Set default maxNollIndex to zk28 in estimateZernikesBase.

.. _lsst.ts.wep-11.3.0:

-------------
11.3.0
-------------

* Add option to bin donut stamps before estimating the wavefront.

.. _lsst.ts.wep-11.2.0:

-------------
11.2.0
-------------

* Change CalcZernikesTask output to be at least 2D for average as well as raw to make integration with MTAOS easier.

.. _lsst.ts.wep-11.1.0:

-------------
11.1.0
-------------

* Make maxRecenteringDistance cut more robust in cutOutDonutsBase by first subtracting median shift and then comparing shifts to maxRecenteringDistance.

.. _lsst.ts.wep-11.0.0:

-------------
11.0.0
-------------

* Add donut image quality checking.

.. _lsst.ts.wep-10.6.0:

-------------
10.6.0
-------------

* Update Image bandLabel setter to handle condition where the bandLabel is string but the string is not a valid BandLabel enumeration.

.. _lsst.ts.wep-10.5.0:

-------------
10.5.0
-------------

* Fix handling of empty exposures in generateDonutDirectDetect.

.. _lsst.ts.wep-10.4.2:

-------------
10.4.2
-------------

* Add pipelines directory to easily share pipeline templates.

.. _lsst.ts.wep-10.4.1:

-------------
10.4.1
-------------

* Add visit to donutStamps metadata.

.. _lsst.ts.wep-10.4.0:

-------------
10.4.0
-------------

* Added random field angles in lsst.ts.wep.utils.modelUtils.forwardModelPair
* Fixed two bugs related to the random number generator in lsst.ts.wep.utils.modelUtils.forwardModelPair
* Added tests for lsst.ts.wep.utils.modelUtils.forwardModelPair

.. _lsst.ts.wep-10.3.0:

-------------
10.3.0
-------------

* Added single-side-of-focus mode to the TIE.

.. _lsst.ts.wep-10.2.0:

-------------
10.2.0
-------------

* Add option to pair intra/extra focal exposures by group dimension.

.. _lsst.ts.wep-10.1.1:

-------------
10.1.1
-------------

* Separate recenterFlags in cutOutDonuts tasks metadata into recenterFlagsExtra and recenterFlagsIntra.

.. _lsst.ts.wep-10.1.0:

-------------
10.1.0
-------------

* Added lsst.ts.wep.utils.modelUtils.forwardModelPair to facilitate forward modeling donuts for testing and data exploration
* Added lsst.ts.wep.utils.plotUtils.plotTieConvergence to diagnose TIE convergence

.. _lsst.ts.wep-10.0.0:

-------------
10.0.0
-------------

* Removed Zernike units configuration from tasks so that tasks always return Zernikes in microns

.. _lsst.ts.wep-9.9.0:

-------------
9.9.0
-------------

* Add auto-dilation option to making blend masks in ImageMapper.
* Fixed bugs with blend offsets for extrafocal image masks.

.. _lsst.ts.wep-9.8.1:

-------------
9.8.1
-------------

* Fixed bug in convertMetadataToHistory that failed when array shape values were floats.

.. _lsst.ts.wep-9.8.0:

-------------
9.8.0
-------------

* Add maxRecenterDistance configuration option to cutOutDonutsBase.

.. _lsst.ts.wep-9.7.0:

-------------
9.7.0
-------------

* Change configuration options for GenerateDonutFromRefitWcsTask to specify filter for photometric catalog as well.

.. _lsst.ts.wep-9.6.0:

-------------
9.6.0
-------------

* Change CombineZernikesSigmaClipTask to use kwargs dict to set arguments in astropy.stats.sigma_clip.

.. _lsst.ts.wep-9.5.8:

-------------
9.5.8
-------------

* Update to use ts_jenkins_shared_library.

.. _lsst.ts.wep-9.5.7:

-------------
9.5.7
-------------

* Update default maxFieldDist in donutSourceSelectorTask.py after analysis in DM-42067 (see ts_analysis_notebooks/aos/vignetting).

.. _lsst.ts.wep-9.5.6:

-------------
9.5.6
-------------

* Move class diagrams to mermaid from plantUML.

.. _lsst.ts.wep-9.5.5:

-------------
9.5.5
-------------

* Correct indices used to calculate Zernike average.
* Update tests to discern whether flags and mean use the same indices.

.. _lsst.ts.wep-9.5.4:

-------------
9.5.4
-------------

* Fix blend centroid coordinates in donut stamp generation.

.. _lsst.ts.wep-9.5.3:

-------------
9.5.3
-------------

* Fixed bug where blended masks have sharp edges when using dilateBlends.

.. _lsst.ts.wep-9.5.2:

-------------
9.5.2
-------------

* Fix units in ExposurePairer and add tests.

.. _lsst.ts.wep-9.5.1:

-------------
9.5.1
-------------

* Fixed compatibility with Batoid 0.6.2

.. _lsst.ts.wep-9.5.0:

-------------
9.5.0
-------------

* Add exposure pairing for full array mode.

.. _lsst.ts.wep-9.4.0:

-------------
9.4.0
-------------

* Added the Danish wavefront estimation algorithm.

.. _lsst.ts.wep-9.3.1:

-------------
9.3.1
-------------

* Added conditional sigma clipping for averaging Zernike coefficients.

.. _lsst.ts.wep-9.3.0:

-------------
9.3.0
-------------

* Added a separate instrument for full-array mode
* Updated the ComCam mask model to match the bug fixes in Batoid

.. _lsst.ts.wep-9.2.1:

-------------
9.2.1
-------------

* Added unit test directly comparing ``ImageMapper`` optical models to Batoid raytracing.

.. _lsst.ts.wep-9.2.0:

-------------
9.2.0
-------------

* Add ``LSSTComCamSim`` as allowed camera type.

.. _lsst.ts.wep-9.1.1:

-------------
9.1.1
-------------

* Fix latiss tests by using getpass, and updating Zk values

.. _lsst.ts.wep-9.1.0:

-------------
9.1.0
-------------

* Added ``jmin`` arguments to Zernike utility functions.
* Added ``jmin`` and ``jmax`` value checks to the Zernike utility functions.

.. _lsst.ts.wep-9.0.0:

-------------
9.0.0
-------------

This is a big backwards-incompatible refactor of WEP. The major changes are:

* Split the ``cwfs`` modules into ``centroid``, and ``estimation``.
* Donut Images are now held by the ``Image`` class. This class is meant to hold information in the global camera coordinate system (CCS).
* A new ``Instrument`` class with new configurations in the ``policy/instruments`` directory. This class holds geometric information about the different telescopes and cameras, as well as interfaces with the Batoid models.
* The ``ImageMapper`` class maps ``Image`` objects between the image and pupil planes, and creates pupil and image masks. The "offAxis" model now uses a real-time band-dependent fit with Batoid. The "onAxis" and "paraxial" models work the same as before.
* The Zernike estimation classes have been generalized to allow different wavefront algorithm classes to plug into ``WfEstimator``.
* The TIE algorithm is implemented in ``estimation.TieAlgorithm``.
* There are new utilities in ``utils`` for fitting mask models and plotting mask models and the ``ImageMapper`` methods.
* ``Instrument`` configuration in tasks is now pulled from the default parameter files for each camera type. Overrides can be provided via the ``instConfigFile`` parameter. With the default instrument configurations, defocal offsets are pulled from the exposure metadata. If ``defocalOffset`` is explicitly set in the ``instConfigFile`` override, that defocal offset is used instead of the values from the exposure metadata.
* The ``donutTemplateSize`` config parameter has been removed from all the relevant tasks, as the new ``ImageMapper`` can predict the required template size. ``initialCutoutPadding`` provides padding beyond this predicted value.
* The ``multiplyMask`` and ``maskGrowthIter`` parameters have been removed from ``CutOutDonutsBase``. To mask blends during TIE fitting, instead use the ``maskKwargs`` parameter of the ``EstimateZernikesTieTask``.
* When estimating Zernikes, the maximum Noll index (jmax) is now a configurable parameter (``maxNollIndex`` in ``EstimateZernikesBaseConfig``). You can also toggle whether estimation starts from zero or from the telescope's instrinsic Zernikes. You can toggle whether the task returns the full optical path difference (OPD) or just the wavefront deviation (OPD - intrinsic Zernikes). You can toggle whether the returned Zernikes start with Noll index 4 (the previous standard), or with index 0 (matching the Galsim convention). You can also set the units of the returned Zernikes.
* The algorithm history can now be saved at the Task level using the ``saveHistory`` option in ``EstimateZernikesBaseConfig``. The history is saved in the task metadata in a json-compatible format. To convert the history back to the native format, use `utils.convertMetadataToHistory`.
* Changing from the native butler coordinate system (data visualization coordinate system with rotated wavefront sensors) to the WEP coordinate system (camera coordinate system with de-rotated wavefront sensors) now happens entirely in ``task.DonutStamp._setWepImage``. Furthermore, the ``defocal_distance`` saved in the stamp is now the detector offset (or equivalent detector offset) rather than the raw focusZ info.
* The AuxTel/LATISS unit tests have been fixed, and the LATISS Zernike calculation test has been explicitly switched to a regression test (rather than an accuracy test).
* Enum's now map to strings instead of integers. This natural Enum-string connection replaces the various utils that previously existed to map between Enums and strings.

.. _lsst.ts.wep-8.3.1:

-------------
8.3.1
-------------

* Update tests to be more robust to DM changes and fix failures after DM stack update to w_2024_08.
* Run black v24.2.

.. _lsst.ts.wep-8.3.0:

-------------
8.3.0
-------------

* Remove mask_comp and mask_pupil from DonutStamp since they don't persist and mask is already contained in MaskedImage stamp.

.. _lsst.ts.wep-8.2.0:

-------------
8.2.0
-------------

* Add background subtraction to cutOutDonutsBase.

.. _lsst.ts.wep-8.1.1:

-------------
8.1.1
-------------

* Replace calls to removed pipeBase.ButlerQuantumContext with pipeBase.QuantumContext.

.. _lsst.ts.wep-8.1.0:

-------------
8.1.0
-------------

* Remove Zemax Coordinate System (ZCS) conversions now that ts_ofc works exclusively in Camera Coordinate System (CCS).

.. _lsst.ts.wep-8.0.4:

-------------
8.0.4
-------------

* Update default config on GenerateDonutFromRefitWcsTask after updates in meas_astrom.

.. _lsst.ts.wep-8.0.3:

-------------
8.0.3
-------------

* Attach locally linear WCSs to DonutStamps.

.. _lsst.ts.wep-8.0.2:

-------------
8.0.2
-------------

* Adds support for MacOS.

.. _lsst.ts.wep-8.0.1:

-------------
8.0.1
-------------

* Add convertZernikesToPsfWidth to zernikeUtils.

.. _lsst.ts.wep-8.0.0:

-------------
8.0.0
-------------

* Save all DonutStamps with images aligned with focal plane science sensors.
* This version will break compatibility in the closed loop with Phosim and ts_phosim going forward.


.. _lsst.ts.wep-7.0.1:

-------------
7.0.1
-------------

* Fix generateDonutDirectDetect when doDonutSelection is not run.

.. _lsst.ts.wep-7.0.0:

-------------
7.0.0
-------------

* Organize all utility functions inside the ``utils`` module.

.. _lsst.ts.wep-6.4.12:

-------------
6.4.12
-------------

* Update ts_pre_commit_config with ruff.

.. _lsst.ts.wep-6.4.11:

-------------
6.4.11
-------------

* Fix GenerateDonutFromRefitWcsTask adding coord_raErr, coord_decErr fields.

.. _lsst.ts.wep-6.4.10:

-------------
6.4.10
-------------

* Update calcZernikesLatissPipeline yaml with instrument-specific setup for generateDonutDirectDetectTask.

.. _lsst.ts.wep-6.4.9:

-------------
6.4.9
-------------

* Replacing lookUpCalibrations function to use the one in lsst.fgcmcal.utilities

.. _lsst.ts.wep-6.4.8:

-------------
6.4.8
-------------

* Add github actions to check version history was updated and linting.
* Fix black and flake8 violations.
* Fix Jenkinfile.

.. _lsst.ts.wep-6.4.7:

-------------
6.4.7
-------------

* Set default optical model for comCam to onAxis.

.. _lsst.ts.wep-6.4.6:

-------------
6.4.6
-------------

* Fix tests that failed due to changes in numpy testing methods and WCS output.

.. _lsst.ts.wep-6.4.5:

-------------
6.4.5
-------------

* Update setup files with pre-commit hooks, run black and isort.

.. _lsst.ts.wep-6.4.4:

-------------
6.4.4
-------------

* In ``utility``, update ``getFilterTypeFromBandLabel`` to return ``FilterType.REF`` if the ``bandLabel`` is not recognized.

.. _lsst.ts.wep-6.4.3:

-------------
6.4.3
-------------

* Fix error in Jenkinsfile that caused git-lfs to fail when running on develop branch.

.. _lsst.ts.wep-6.4.2:

-------------
6.4.2
-------------

* Move fits files to git-lfs.

.. _lsst.ts.wep-6.4.1:

-------------
6.4.1
-------------

* Add documentation explaining how to run the WEP pipeline on the USDF batch system.

.. _lsst.ts.wep-6.4.0:

-------------
6.4.0
-------------

* Create generateDonutCatalogUtils to store common methods.
* Update generateDonutCatalogOnlineTask to match output of other generateDonutCatalog...Tasks.

.. _lsst.ts.wep-6.3.5:

-------------
6.3.5
-------------

* Make sure output from empty catalogs match that expected from catalogs with sources in donutSourceSelectorTask.
* Add tests for run method in donutSourceSelectorTask.

.. _lsst.ts.wep-6.3.4:

-------------
6.3.4
-------------

* Patch refCatalogInterface to eliminate warnings from latest version of daf_butler.

.. _lsst.ts.wep-6.3.3:

-------------
6.3.3
-------------

* Change filter name in testData/gen3TestRepo camera fits files to comply with new obs_lsst convention.

.. _lsst.ts.wep-6.3.2:

-------------
6.3.2
-------------

* Change CWFS pipeline configuration files to have 1.5mm offset included and to handle this properly in CWFS version of tasks.

.. _lsst.ts.wep-6.3.1:

-------------
6.3.1
-------------

* Directly calculate dI/dz in Algorithm, without the intermediate dI.
* Save dI/dz and I0 in Algorithm history when debugLevel>=1.

.. _lsst.ts.wep-6.3.0:

-------------
6.3.0
-------------

* Add filterLabel property to CompensableImage.

.. _lsst.ts.wep-6.2.0:

-------------
6.2.0
-------------

* Add optional pipeline task to fit WCS from direct detect donut catalogs and generate new donut catalog from reference catalogs with fit WCS.

.. _lsst.ts.wep-6.1.3:

-------------
6.1.3
-------------

* Add license information to test_generateDonutDirectDetectTask.

.. _lsst.ts.wep-6.1.2:

-------------
6.1.2
-------------

* Import MaskedImage directly from afw.image to fix errors from change in w_2023_16.

.. _lsst.ts.wep-6.1.1:

-------------
6.1.1
-------------

* Fix blend_centroid_x and blend_centroid_y to only return donuts bright enough to count as blended when maxBlended is greater than the total number of donuts.

.. _lsst.ts.wep-6.1.0:

-------------
6.1.0
-------------

* Add optional ability to specify filter in GenerateDonutCatalogWcsTask.

.. _lsst.ts.wep-6.0.2:

-------------
6.0.2
-------------

* Fix assignment of blend_centroid_x and blend_centroid_y in donut catalogs.

.. _lsst.ts.wep-6.0.1:

-------------
6.0.1
-------------

* Redesign and enhance documentation to match style and detail of other TS repositories.

.. _lsst.ts.wep-6.0.0:

-------------
6.0.0
-------------

* Rename all modules to start with lowercase in order to align with DM convention.
* Add information into documentation about how this new change breaks repositories with data processed with older versions of ts_wep and how to fix it.

.. _lsst.ts.wep-5.1.0:

-------------
5.1.0
-------------

* Add bandpass information into DonutStamp objects.

.. _lsst.ts.wep-5.0.1:

-------------
5.0.1
-------------

* Run black v23.1.0.

.. _lsst.ts.wep-5.0.0:

-------------
5.0.0
-------------

* Remove deprecated keywords in cwfs/Tool.py and deprecated function in cwfs/CompensableImage.py.
* Remove deprecated EstimateZernikes Tasks.
* Remove deprecated pipelineConfig test files.

.. _lsst.ts.wep-4.2.3:

-------------
4.2.3
-------------

* Add transposeImages as optional config to CalcZernikesTask.

.. _lsst.ts.wep-4.2.2:

-------------
4.2.2
-------------

* Add flux sort into GenerateDonutDirectDetectTask to make it consistent with other catalog generation tasks.

.. _lsst.ts.wep-4.2.1:

-------------
4.2.1
-------------

* Use nan string instead of None so we can convert to float and use writeFits method in DonutStamps successfully and save in butler.

.. _lsst.ts.wep-4.2.0:

-------------
4.2.0
-------------

* Add DonutQuickMeasurementTask.py to incorporate quick donut detection and measurement using LSST Science Pipelines.
* Integrate DonutQuickMeasurementTask into GenerateDonutDirectDetectTask to speed up direct detection catalog generation.

.. _lsst.ts.wep-4.1.0:

-------------
4.1.0
-------------

* GenerateDonutCatalogWcsTask takes filter information from exposures automatically.
* DonutSourceSelectorTask uses policy/task/magLimitStar.yaml for default magnitude limits.

.. _lsst.ts.wep-4.0.4:

-------------
4.0.4
-------------

* Update calls to deprecated LoadIndexedReferenceObjectsTask to use LoadReferenceObjectsTask.

.. _lsst.ts.wep-4.0.3:

-------------
4.0.3
-------------

* Add blend_centroid_x and blend_centroid_y to GenerateDonutDirectDetectTask catalogs.

.. _lsst.ts.wep-4.0.2:

-------------
4.0.2
-------------

* Fix test_estimateZernikesCwfsTask call to ButlerQuantumContext.

.. _lsst.ts.wep-4.0.1:

-------------
4.0.1
-------------

* Remove Gen2 daf_persistence from UPS table.

.. _lsst.ts.wep-4.0.0:

-------------
4.0.0
-------------

* Add masked deblending to CompensableImage and pipeline tasks.
* Change how DonutSourceSelectorTask works by adding minBlendedSeparation parameter and changing DonutRadius to unblendedSeparation parameter.

.. _lsst.ts.wep-3.2.0:

-------------
3.2.0
-------------

* Port Latiss functionality from EstimateZernikesLatissTask into CutOutDonutsScienceSensorTask + CalcZernikesTask pipeline.
* Deprecate EstimateZernikes family of tasks. These tasks will no longer be updated and will be removed after January 2023.

.. _lsst.ts.wep-3.1.5:

-------------
3.1.5
-------------

* Throw exception when auxTel is trying to use offAxis model.

.. _lsst.ts.wep-3.1.4:

-------------
3.1.4
-------------

* Remove imageCoCenter step from Algorithm.
* Add DeprecationWarning that imageCoCenter function in CompensableImage will be removed after January 2023.

.. _lsst.ts.wep-3.1.3:

-------------
3.1.3
-------------

* Added default value to DonutStamp for DFC_DIST to allow the butler to read DonutStamp from repositories created with older versions of ts_wep.

.. _lsst.ts.wep-3.1.2:

-------------
3.1.2
-------------

* Update phosimOutput corner sensors test files.

.. _lsst.ts.wep-3.1.1:

-------------
3.1.1
-------------

* Fix tests pipeline yaml files updating the ISR setting to use 'MEDIAN' for overscan fit type.
* Remove obsolete _generateTestExposures.
* Fix `test_generateDonutDirectDetectTask.py`

.. _lsst.ts.wep-3.1.0:

-------------
3.1.0
-------------

* Added a history to the Algorithm class that stores intermediate products of the algorithm (see `Algorithm.getHistory()`).
* Fixed the algorithm so that it is once again symmetric with respect to I1 and I2.
  This involved simplifying the way that mask and image orientation are handled for the extrafocal image (see below).
* Added the option to create masks in the orientation of the original images by setting `compensated=False` in `CompensableImage.makeMask()`.

.. _lsst.ts.wep-3.0.1:

-------------
3.0.1
-------------

* Fix ``test_generateDonutCatalogWcsTask.py`` to work with more recent versions of the DM stack.

.. _lsst.ts.wep-3.0.0:

-------------
3.0.0
-------------

* Refactor tasks to directly accept instrument parameters in their configuration.

.. _lsst.ts.wep-2.7.0:

-------------
2.7.0
-------------

* Remove dictionary defining allowable offsets in Instrument.py and replace with settable parameter.
* Allow Instrument.py to be configured directly from dictionary of instrument parameters in addition to policy file.

.. _lsst.ts.wep-2.6.0:

-------------
2.6.0
-------------

* Replace getters and setters in Instrument.py with properties to make more pythonic.
* Update Algorithm, CompensableImage and DonutTemplateModel with new Instrument.py design.

.. _lsst.ts.wep-2.5.8:

-------------
2.5.8
-------------

* Change focusZ in headers of repackaged phosim data to be in mm instead of microns after phosim_utils update.

.. _lsst.ts.wep-2.5.7:

-------------
2.5.7
-------------

* Add defocal distance into DonutStamp.

.. _lsst.ts.wep-2.5.6:

-------------
2.5.6
-------------

* Fix task input order in test_estimateZernikes... tests.

.. _lsst.ts.wep-2.5.5:

-------------
2.5.5
-------------

* Change default maxFieldDistance in DonutSourceSelectorTask.py to 1.813 degrees based upon results from DM-33180.
* Fix test in test_calcZernikesTaskScienceSensor to use correct intraFocal dataId.

.. _lsst.ts.wep-2.5.4:

-------------
2.5.4
-------------

* Update science sensor and LATISS tasks to get focusZ from exposure visitInfo instead of metadata after update in DM-35186.

.. _lsst.ts.wep-2.5.3:

-------------
2.5.3
-------------

* Update tests and gen3TestRepo to work with latest version of the stack (w_2022_28).

.. _lsst.ts.wep-2.5.2:

-------------
2.5.2
-------------

* Add ComCam to donutTemplateModel.
* Add error message to donutTemplateModel for AuxTel if not run with 'onAxis' optical model.

.. _lsst.ts.wep-2.5.1:

-------------
2.5.1
-------------

* Correct orientation of masks in pipeline tasks.

.. _lsst.ts.wep-2.5.0:

-------------
2.5.0
-------------

* Update names of cMask to mask_comp (padded), pMask to mask_pupil (non-padded)
* Correct output of getPaddedMask to mask_comp, getNonPaddedMask to mask_pupil

.. _lsst.ts.wep-2.4.4:

-------------
2.4.4
-------------

* Added documentation link to the README.

.. _lsst.ts.wep-2.4.3:

-------------
2.4.3
-------------

* Fix online documentation build errors.

.. _lsst.ts.wep-2.4.2:

-------------
2.4.2
-------------

* Remove matplotlib backend switching in PlotUtil.py

.. _lsst.ts.wep-2.4.1:

-------------
2.4.1
-------------

* Add information on Jupyter Notebooks in ts_analysis_notebooks to README.

.. _lsst.ts.wep-2.4.0:

-------------
2.4.0
-------------

* Add CutOutDonuts tasks and CalcZernikesTask to separate cutting out donut stamps and calculating Zernikes from donut stamps as separate tasks.

.. _lsst.ts.wep-2.3.8:

-------------
2.3.8
-------------

* Remove phosim_utils dependency.

.. _lsst.ts.wep-2.3.7:

-------------
2.3.7
-------------

* Optimize CWFS algorithms.

.. _lsst.ts.wep-2.3.6:

-------------
2.3.6
-------------

* Fix rotation of sensors in EstimateZernikesBase.

.. _lsst.ts.wep-2.3.5:

-------------
2.3.5
-------------

* Update scipy.ndimage namespace to fix deprecation warnings.
* Run black v22.3.

.. _lsst.ts.wep-2.3.4:

-------------
2.3.4
-------------

* Fix test for `EstimateZernikesLatissTask`, to run for any user with /repo/main/ access.

.. _lsst.ts.wep-2.3.3:

-------------
2.3.3
-------------

* Add donut location configuration setting to `DonutSourceSelectorTask`.

.. _lsst.ts.wep-2.3.2:

-------------
2.3.2
-------------

* Change `CombineZernikesSigmaClip` to use the more robust `mad_std` standard deviation algorithm.
* Add `maxZernClip` configuration parameter to `CombineZernikesSigmaClip`.
* Change `CombineZernikes` metadata to use integer flags.

.. _lsst.ts.wep-2.3.1:

-------------
2.3.1
-------------

* Rely on GalSim for Zernike and Cartesian polynomial evaluation.

.. _lsst.ts.wep-2.3.0:

-------------
2.3.0
-------------

* Add `EstimateZernikesLatissTask` to process auxTel data
* Add `GenerateDonutDirectDetectTask` to find donuts with template fitting
* Add choices for binary image creation in `DonutDetector`
* Add `getCamType` and `getDefocalDisInMm` to `Utility`
* Add donut template for auxTel in  `DonutTemplateModel`

.. _lsst.ts.wep-2.2.4:

-------------
2.2.4
-------------

* Update Jenkinsfile to always pull the image before new builds and improve cleanup stages to make build more robust.

.. _lsst.ts.wep-2.2.3:

-------------
2.2.3
-------------

* Change `EstimateZernikesCwfsTask` to be able to accept only a single pair of wavefront sensors.
* Remove `runQuantum` function from `EstimateZernikesScienceSensorTask` since it does not add any functionality now that the task gets the camera from the butler.

.. _lsst.ts.wep-2.2.2:

-------------
2.2.2
-------------

* Update functions marked deprecated as of stack version `w_2022_06`.

.. _lsst.ts.wep-2.2.1:

-------------
2.2.1
-------------

* Distinguish AuxTel ZWO camera from LATISS

.. _lsst.ts.wep-2.2.0:

-------------
2.2.0
-------------

* Add CombineZernikes...Tasks that combine the Zernike coefficients from multiple donut pairs into a single set of coefficients.

.. _lsst.ts.wep-2.1.4:

-------------
2.1.4
-------------

* Remove `timeMethod` deprecation warnings and use static calibration camera.

.. _lsst.ts.wep-2.1.3:

-------------
2.1.3
-------------

* Fix maxBlended parameter in DonutSourceSelectorTask and improve tests to check this configuration setting.

.. _lsst.ts.wep-2.1.2:

-------------
2.1.2
-------------

* Make sure catalogs from GenerateDonutCatalog...Tasks have same columns.

.. _lsst.ts.wep-2.1.1:

-------------
2.1.1
-------------

* Get camera from the butler when running pipeline tasks.

.. _lsst.ts.wep-2.1.0:

-------------
2.1.0
-------------

* Refactor GenerateDonutCatalog*.py tasks.
* Update EstimateZernikes...Tasks after DonutCatalog refactor.

.. _lsst.ts.wep-2.0.4:

-------------
2.0.4
-------------

* Add DonutSourceSelectorTask to task module.

.. _lsst.ts.wep-2.0.3:

-------------
2.0.3
-------------

* Add RefCatalogInterface to task module.

.. _lsst.ts.wep-2.0.2:

-------------
2.0.2
-------------

* Patch to work with weekly `w_2022_2`:
    * `loadSkyCircle` no longer returns centroid column, use `loadPixelBox` instead.

.. _lsst.ts.wep-2.0.1:

-------------
2.0.1
-------------

* Patch to work with latest weekly.
* Update Jenkinsfile for CI job:
    * git command is no longer working after the latest update on our Jenkins server.
    * update path to plantuml.

.. _lsst.ts.wep-2.0.0:

-------------
2.0.0
-------------

* Removed code not used in Gen3 Pipelines.

.. _lsst.ts.wep-1.8.2:

-------------
1.8.2
-------------

* Removed CreatePhosimDonutTemplates.py and moved to `ts_phosim`.

.. _lsst.ts.wep-1.8.1:

-------------
1.8.1
-------------

* Get sensor orientation and field position directly from camera through new DonutStamp objects instead of using SourceProcessor.
* Fix rotation of postage stamps sent to WFEsti.

.. _lsst.ts.wep-1.8.0:

-------------
1.8.0
-------------

* Refactored DonutStamp.py and added ability to recreate masks as afwImage.Mask objects.

.. _lsst.ts.wep-1.7.10:

-------------
1.7.10
-------------

* Save outputZernikes for pairs of wavefront detectors not just a single output for all detectors.

.. _lsst.ts.wep-1.7.9:

-------------
1.7.9
-------------

* Remove _shiftCenterWfs from Source Processor.

.. _lsst.ts.wep-1.7.8:

-------------
1.7.8
-------------

* Update stamp rotations to work with CWFS.

.. _lsst.ts.wep-1.7.7:

-------------
1.7.7
-------------

* Update focalplanelayout.txt with new Euler angle for SW0 sensors.

.. _lsst.ts.wep-1.7.6:

-------------
1.7.6
-------------
* Update donutStamp with archive property.
* Add `LSSTCam/calib` to collections path in test Gen3 pipelines.

.. _lsst.ts.wep-1.7.5:

-------------
1.7.5
-------------

* Break generic pieces of GenerateDonutCatalogOnlineTask.py into GenerateDonutCatalogOnlineBase.py
* Add GenerateDonutCatalogWcsTask.py to calculate donut catalogs when WCS is available

.. _lsst.ts.wep-1.7.4:

-------------
1.7.4
-------------

* Remove old e-image corner wavefront sensor files.
* Add updated corner wavefront sensor test data.
* Add CWFS Zernikes code and tests.

.. _lsst.ts.wep-1.7.3:

-------------
1.7.3
-------------

* Break generic pieces of EstimateZernikesFamTask.py into EstimateZernikesBase.py

.. _lsst.ts.wep-1.7.2:

-------------
1.7.2
-------------

* Fix ``append`` and ``extend`` methods in ``DonutStamps.py``.
* Update tests in ``test_donutStamps.py`` to properly check ``append`` and ``extend`` methods.

.. _lsst.ts.wep-1.7.1:

-------------
1.7.1
-------------

* Update ``FOCUSZ`` parameter in test data.

.. _lsst.ts.wep-1.7.0:

-------------
1.7.0
-------------

* Replace ``WcsSol`` by DM's wcs code in ``GenerateDonutCatalogOnlineTask``.
* Fix intra/extra zernike selection.

.. _lsst.ts.wep-1.6.9:

-------------
1.6.9
-------------

* Add focusz as an argument to repackagePhosimImages in CreatePhosimDonutTemplates.py

.. _lsst.ts.wep-1.6.8:

-------------
1.6.8
-------------

* Return both raw and averaged Zernikes to Butler repository in EstimateZernikesFamTask.py.

.. _lsst.ts.wep-1.6.7:

-------------
1.6.7
-------------

* Fix flake error and update Jenkinsfile

.. _lsst.ts.wep-1.6.6:

-------------
1.6.6
-------------

* Remove 90 degree offset from WcsSol.py now that phosim headers are updated.

.. _lsst.ts.wep-1.6.5:

-------------
1.6.5
-------------

* Use `FOCUSZ` header information in EstimateZernikesFamTask.py.

.. _lsst.ts.wep-1.6.4:

-------------
1.6.4
-------------

* Add EstimateZernikesFamTask.py to calculate Zernike coefficients in full-array mode through a Gen 3 pipeline.

.. _lsst.ts.wep-1.6.3:

-------------
1.6.3
-------------

* Add DonutStamp and DonutStamps storage classes to hold postage stamps of donuts.

.. _lsst.ts.wep-1.6.2:

-------------
1.6.2
-------------

* Update ROTANG header in realComcam test files

.. _lsst.ts.wep-1.6.1:

-------------
1.6.1
-------------

* Update GenerateDonutCatalogOnlineTask.py to get instrument directly from pipeline configuration.
* Setup `ctrl_mpexec` package in Jenkinsfile so tests can run `pipetask` command.

.. _lsst.ts.wep-1.6.0:

-------------
1.6.0
-------------

* Create new task module
* Add GenerateDonutCatalogOnlineTask.py in task module
* Add `tests/testData/gen3TestRepo` as sample Gen 3 repo for testing

.. _lsst.ts.wep-1.5.9:

-------------
1.5.9
-------------

* Build and upload documentation as part of the CI job.
* Use develop-env image for the CI job, due to the need of java to build the documentation.
* Disable concurrent builds.
* Fix docstring in `SourceSelector.connect` method.

.. _lsst.ts.wep-1.5.8:

-------------
1.5.8
-------------

* Reformat the code by `black` v20.8b1.

.. _lsst.ts.wep-1.5.7:

-------------
1.5.7
-------------

* Update import of `DetectorType`.

.. _lsst.ts.wep-1.5.6:

-------------
1.5.6
-------------

* Reformat code with `black`.

.. _lsst.ts.wep-1.5.5:

-------------
1.5.5
-------------

* Add `DonutDetector` class.

.. _lsst.ts.wep-1.5.4:

-------------
1.5.4
-------------

* Update to using ``LsstCamMapper`` and new geometry, including ``focalplanelayout.txt``

.. _lsst.ts.wep-1.5.3:

-------------
1.5.3
-------------

* Add ``DonutTemplatePhosim`` class.
* Add ``CreatePhosimDonutTemplates`` class and add ``bin.src/runCreatePhosimDonutTemplates.py``

.. _lsst.ts.wep-1.5.2:

-------------
1.5.2
-------------

* Fix the ``ZernikeMaskedFit()`` when passing masked data

.. _lsst.ts.wep-1.5.1:

-------------
1.5.1
-------------

* Add donut template classes to make templates for ``CentroidConvolveTemplate``.
* Add ``DonutTemplateFactory``, ``DonutTemplateDefault``, and ``DonutTemplateModel``.

.. _lsst.ts.wep-1.5.0:

-------------
1.5.0
-------------

* Add ``CentroidConvolveTemplate`` as a new centroid finding method.

.. _lsst.ts.wep-1.4.9:

-------------
1.4.9
-------------

* Unify the line ending to LF.

.. _lsst.ts.wep-1.4.8:

-------------
1.4.8
-------------

* Remove the ``abbrevDectectorName()`` and ``expandDetectorName()``.
* Remove the unused arguments of ``epoch``, ``includeDistortion``, and ``mjd`` in WCS related functions.
* Fix the ``calcWfErr()`` for the **LsstCamMapper**.

.. _lsst.ts.wep-1.4.7:

-------------
1.4.7
-------------

* Remove ``sims`` and ``obs_lsstSim`` dependencies.
* Update WCS code to use ``obs_lsst``.

.. _lsst.ts.wep-1.4.6:

-------------
1.4.6
-------------

* Use the ``sims_w_2020_38``.

.. _lsst.ts.wep-1.4.5:

-------------
1.4.5
-------------

* Use the ``sims_w_2020_36``.
* Support the LSST full-array mode (FAM). Add the classes of **BaseCwfsTestCase** and **BaseBscTestCase**.
* Put the limits of star's magnitude into a configuration file.
* Remove the serialization functions in **FilterType** enum.

.. _lsst.ts.wep-1.4.4:

-------------
1.4.4
-------------

* Use the ``pybind11`` instead of ``cython``.
* Add the ``clang-format`` check to ``.githooks``.

.. _lsst.ts.wep-1.4.3:

-------------
1.4.3
-------------

* Reformat the code by ``black``.
* Add the ``black`` check to ``.githooks``.
* Ignore ``flake8`` check of E203 ans W503 for the ``black``.
* Use the ``sims_w_2020_21``.

.. _lsst.ts.wep-1.4.2:

-------------
1.4.2
-------------

* Improved handling of IO errors - catch more OS Errors instead of only file not exists.

.. _lsst.ts.wep-1.4.1:

-------------
1.4.1
-------------

* Add the function to recenter the donut image with the template.
* Add the instrument and test data of auxilirary telescope.

.. _lsst.ts.wep-1.4.0:

-------------
1.4.0
-------------

* Use the ``sims_w_2020_15``.
* Use the factory pattern for deblend module.

.. _lsst.ts.wep-1.3.9:

-------------
1.3.9
-------------

* Use the ``sims_w_2020_14``.

.. _lsst.ts.wep-1.3.8:

-------------
1.3.8
-------------

* Use the ``sims_w_2020_07``.

.. _lsst.ts.wep-1.3.7:

-------------
1.3.7
-------------

* Use the ``sims_w_2020_06``.
* Skip two tests in **test_butlerWrapper.py** and **test_camIsrWrapper.py** for the bugs in upstream.
* Feedback to DM team.

.. _lsst.ts.wep-1.3.6:

-------------
1.3.6
-------------

* Use the ``sims_w_2020_04``.

.. _lsst.ts.wep-1.3.5:

-------------
1.3.5
-------------

* Use the ``sims_w_2019_50``.

.. _lsst.ts.wep-1.3.4:

-------------
1.3.4
-------------

* Use the ``sims_w_2019_38``.

.. _lsst.ts.wep-1.3.3:

-------------
1.3.3
-------------

* Use the ``sims_w_2019_31``.
* Remove the ``conda`` package installation in **Jenkinsfile**.
* Update the permission of workspace after the unit test.

.. _lsst.ts.wep-1.3.2:

-------------
1.3.2
-------------

* Use the ``sims_w_2019_29``.
* Add the unit tests of ``cwfs`` module to check the outputs of cython related code.
* Move the ``plotImage()`` from **Tool.py** to **PlotUtil.py**.
* Install the ``ipython`` in **Jenkinsfile** to make the test environment to be consistent with the development.

.. _lsst.ts.wep-1.3.1:

-------------
1.3.1
-------------

* Use the factory pattern for centroid find algorithms.
* Move the **SensorWavefrontError** class of ``ts_ofc`` to here.

.. _lsst.ts.wep-1.3.0:

-------------
1.3.0
-------------

* Use ``sims_w_2019_24``.
* Support the eimage.
* Enable to update and save the setting file.

.. _lsst.ts.wep-1.2.9:

-------------
1.2.9
-------------

* Use ``sims_w_2019_22``.
* Adapt the new version of ``ip_isr`` that fixes the bug that can not do the ISR continuously.

.. _lsst.ts.wep-1.2.8:

-------------
1.2.8
-------------

* Use ``sims_w_2019_20``.

.. _lsst.ts.wep-1.2.7:

-------------
1.2.7
-------------

* Put the default BSC path and sky file path in default ``yaml`` file.
* Concrete **WEPCalculation** class will connect and disconnect the database at each query.
* Use ``sims_w_2019_18``.

.. _lsst.ts.wep-1.2.6:

-------------
1.2.6
-------------

* Utilize the interface classes to main telescope active optics system (MTAOS).
* Use ``sims_w_2019_17``.

.. _lsst.ts.wep-1.2.5:

-------------
1.2.5
-------------

* Support the ``documenteer``.

.. _lsst.ts.wep-1.2.4:

-------------
1.2.4
-------------

* Use the ``yaml`` format for configuration files of ``cwfs`` module.
* Use ``sims_w_2019_15``.

.. _lsst.ts.wep-1.2.3:

-------------
1.2.3
-------------

* Add the ``eups`` as the package manager.
* Use ``sims_w_2019_12``.

.. _lsst.ts.wep-1.2.2:

-------------
1.2.2
-------------

* Add the **RawExpData** class and update the related functions.

.. _lsst.ts.wep-1.2.1:

-------------
1.2.1
-------------

* Add the interface to **MTAOS** in ``ctrlIntf`` module.

.. _lsst.ts.wep-1.1.1:

-------------
1.1.1
-------------

* Updated to use the scientific pipeline of ``sims_w_2019_02``.
* Add the referece filter type.

.. _lsst.ts.wep-1.1.0:

-------------
1.1.0
-------------

* Updated the WEP to use the ``obs_lsst`` and scientific pipeline of ``sims_w_2018_47``.
* The ``phosim_utils`` is used to repackage the PhoSim output amplifer images to the format of multi-extention FITS.

.. _lsst.ts.wep-1.0.1:

-------------
1.0.1
-------------

* Updated the WEP to use the obs_lsst and scientific pipeline of ``sims_w_2018_47``.
* The phosim_utils is used to repackage the PhoSim output amplifer images to the format of multi-extention FITS.

.. _lsst.ts.wep-1.0.0:

-------------
1.0.0
-------------

* Finished the WEP in totally ideal condition with the scientific pipeline v.14.
