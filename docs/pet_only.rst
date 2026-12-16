PET-only processing (experimental)
==================================

``--pet-only`` builds a PET preprocessing workflow without a participant T1w
image. The standard spaces requested with ``--output-spaces`` are both the
registration targets and the spaces of the quantitative PET and atlas outputs.
The default is ``MNI152NLin2009cAsym:res-1``, with no subject T1w output.
When ``--output-spaces`` is omitted, PET, atlas labels, sampling support, TACs,
and morphometry therefore use the template's 1 mm isotropic grid. Explicit
output-space selections remain supported: ``:res-2`` uses the 2 mm template
grid, and ``:res-native`` retains PET voxel spacing in template space.
Each requested space is processed independently after shared motion estimation.

This first implementation uses the **T1w template image** in the requested
TemplateFlow space as the fixed registration reference. This does not require
a subject MRI. Tracer-specific PET template discovery and selection are future
extensions to the resource resolver; no tracer is automatically matched today.
Direct PET-to-T1w-template registration remains experimental and needs
evaluation for the intended tracer, uptake window, and population.

Example
-------

.. code-block:: console

   petprep /bids /out participant \
     --pet-only \
     --output-spaces MNI152NLin2009cAsym:res-1 \
     --seg Schaefer2018100Parcels7Networks \
     --petref first5min

The example selects a cortical atlas already represented in PETPrep's atlas
configuration. It illustrates the interface, not a validated registration
recipe for every tracer. Required template and atlas files must be accessible
through TemplateFlow, including its local cache for offline processing.

Use separate output directories for PET-only and anatomical processing of the
same dataset. Both workflows use the same BIDS filename for normalized PET at
a given space and resolution. PETPrep checks the output directory before
building the workflow. For older directories it uses run logs and derivative
metadata to identify the mode. If the directory contains mixed outputs or its
mode cannot be identified, choose a fresh output directory. To reuse an
anatomical run's motion estimates, pass its directory as a ``--derivatives``
input and write the PET-only results to the new directory.

PETPrep writes the methods text to ``logs/CITATION.md`` in the output
directory. This file describes motion handling, the PET registration reference,
normalization to each requested template, and regional measurements with the
selected segmentation. When a reference mask is requested, it also describes
the preset or custom labels used to construct the mask and extract the
reference time-activity curve.
When derivatives are reused, the methods text still describes how the PET
frames were aligned, how the registration reference was formed, and how the
data were normalized and resampled. PETPrep records the motion-estimation
settings in the transform JSON sidecar under ``HeadMotionCorrection`` for both
PET-only and PET+MRI fits. For older PETPrep derivatives that record only the
producer, the text describes the motion estimator and omits unrecorded fit settings.
PETPrep cites TemplateFlow and the publications associated with the selected
atlas. A community or local TemplateFlow atlas without a publication listed in
PETPrep is identified by its atlas name and cited through TemplateFlow.

Motion, reference, and normalization
-----------------------------------

For dynamic PET, PETPrep's existing HMC workflow estimates per-frame transforms.
The registration reference is then built from motion-corrected PET. For static
3D or singleton 4D input, no HMC estimation is needed: identity motion transforms
and a 3D reference are used.

In participant and session reports, **PET Acquisition and Workflow Summary**
shows each acquisition's radiotracer, injected dose and units, time zero, and
scan duration when available from the BIDS metadata. Frame timing is shown as
the number of frames, their start times, and their durations in seconds.

For each dynamic acquisition processed with motion correction, the PET section
of the HTML report includes a **Motion correction** figure. Hover over the
figure to compare the original and motion-corrected frames side by side in
native PET space. The plot beneath the images shows the framewise displacement
in millimeters for each frame.

``--petref`` continues to control reference construction. PET-only processing
defaults to ``twa`` and supports ``template``, ``twa``, ``sum``, and ``first5min``.
``template`` refers to the within-run HMC template, independently of the fixed
TemplateFlow target. If motion correction is explicitly disabled, this strategy
uses a time-weighted reference instead. ``auto`` currently depends on anatomical
registration scoring and is rejected when explicitly requested in PET-only mode.
``first5min`` uses the 0–300 second interval in ``FrameTimesStart`` coordinates;
it does not silently reinterpret the window as injection-relative time.

Motion estimation retains PETPrep's existing settings and external dependencies,
including FreeSurfer's ``MRIConvert`` and ``RobustTemplate`` for dynamic runs.
Frames preceding the HMC start threshold inherit the first estimated transform;
consider this behavior when early frames define the normalization reference.

Stages and derivative reuse
---------------------------

The PET-only workflow logs six stages during workflow construction.

1. **Motion estimation or reuse** (``pet_motion_wf``). Discover precomputed
   motion derivatives through ``--derivatives``, as in the anatomical workflow.
   If a matching pair is available, omit the HMC estimation workflow. Otherwise,
   estimate motion using the existing ``init_pet_hmc_wf``. Static PET and
   ``--hmc-off`` use identity transforms.
2. **Reference construction** (``pet_reference_wf``). Apply the selected motion
   transforms and construct the requested ``--petref`` image. ``template`` uses
   the HMC reference directly. Changing ``--petref`` does not require repeating
   motion estimation. An existing reference with the requested strategy label
   and matching sidecar settings skips reference construction.
3. **Direct template registration** (``pet_template_reg_wf``). Register the
   selected PET reference to each requested TemplateFlow target, or reuse a
   transform whose sidecar identifies the same reference and target images.
4. **Resampling** (``pet_volumetric_resample_wf`` and ``support_resample_wf``).
   Apply motion and template transforms to the original frames and sampling
   support in one interpolation, or reuse the normalized PET and support images.
5. **Atlas measurements** (``template_segmentation`` and ``pet_tacs_wf``).
   Sample the atlas on the PET output grid, measure regional volumes and TACs,
   and show the sampled atlas in the HTML report.
6. **Reference mask generation** (``pet_refmask_wf``). When
   ``--ref-mask-name`` is set, generate the selected mask for each requested
   target, measure its volume and extract its TAC. The log names the mask, atlas,
   target space and resolution. Runs without a reference mask log this stage as skipped.

Previously estimated motion from an anatomical or PET-only run, and reference,
registration, and resampling results from a PET-only run, can be reused with a
fresh or cleaned working directory:

.. code-block:: console

   petprep /bids /out participant \
     --pet-only --seg MASSP20 --petref first5min \
     --derivatives petprep=/previous/petprep \
     -w /work --clean-workdir

Motion reuse requires both native ``desc-hmc_petref.nii.gz`` and
``from-orig_to-petref_mode-image[_desc-hmc]_xfm.txt`` for the same acquisition
in the same derivative dataset. Historical transform filenames without
``desc-hmc`` are supported. PET-only runs that estimate motion save this pair
using the existing PETPrep derivative writers. Static PET and ``--hmc-off``
runs keep their identity transforms in the work directory. The registration
reference is written separately as ``desc-<petref>_petref``.
Earlier experimental PET-only runs with ``--hmc-off`` could write identities
under the HMC filenames. For those 4D runs, use derivatives from a known
motion-corrected run or estimate motion again.
The selected pair is checked for a 3D reference and the correct number of motion
transforms. Incomplete or ambiguous matches raise an error rather than combining
unrelated references and transforms. A later unrelated or incomplete derivative
dataset does not replace an already discovered complete pair.

With reusable motion derivatives, the log reports
``PET Stage 1: Found head motion correction transforms and petref - skipping Stage 1``.
When no matching registration reference exists, the reference stage resamples frames
to construct ``first5min``, ``twa``, or ``sum``; this applies existing motion
transforms without estimating motion again. ``--hmc-off`` ignores cached motion
derivatives. To estimate motion with changed HMC settings, omit the corresponding
derivative dataset.

Stages 2–4 use derivative filenames and their ordinary JSON sidecars:

* The native reference is labelled by ``--petref``, for example
  ``sub-001_ses-01_desc-first5min_petref.nii.gz``. PETPrep checks for this file
  for the same acquisition. Its sidecar records the reference strategy, frame
  timing, and whether motion correction was enabled. For a fitted dynamic
  series, its ``MotionFit`` field includes SHA-256 digests of the native HMC
  reference and the framewise transforms. A reference can be reused across
  derivative datasets when it matches the selected motion fit.
* Transform sidecars record ``Sources``: the strategy-labelled PET reference,
  the TemplateFlow target image, and its brain mask. PETPrep checks these names,
  the digest of the selected reference (``PETReferenceSHA256``), the reference
  settings, target space/cohort/resolution, and the ANTs settings
  (including ``--sloppy``). ``RegistrationMask`` records the template mask source,
  physical dilation radius, and masked stages. Both transforms and the warped
  reference must exist and have matching mask settings.
* Normalized PET and support sidecars identify the source PET and transform in
  ``Sources`` and retain the transform's ``RegistrationSources`` and settings.
  Both images must match before resampling can be skipped.

Matching uses the derivative datasets passed to ``--derivatives``, independently
of the working directory, and is evaluated separately for each target.
The 1 mm default writes ``res-1`` derivatives. Earlier ``res-native`` or
``res-2`` target derivatives do not satisfy this request; compatible native
motion and registration-reference derivatives remain reusable.

.. list-table:: Effects of changing settings
   :header-rows: 1
   :widths: 35 65

   * - Change
     - Processing
   * - Only ``--seg``
     - Reuse stages 2–4; resolve the new atlas and regenerate morphometry and TACs.
   * - Only ``--ref-mask-name`` or ``--ref-mask-index``
     - Reuse matching motion, reference, registration and resampling derivatives.
       Generate the requested reference mask and its measurements on the PET output grid.
   * - ``--petref`` or frame timing
     - Reuse a matching labelled reference if available; otherwise build it.
       Refit registration and resample when their provenance no longer matches.
       Retain reusable motion.
   * - Target space, cohort, resolution, template filename, or ANTs recipe
     - Reuse the native reference; rerun registration and resampling for affected targets.
   * - Missing normalized PET or support image
     - Reuse the reference and registration; regenerate resampled outputs.

Segmentation is excluded from the reuse checks. Atlas resource
provenance, overlays, morphometry, and TACs are generated for the current request.
Anatomical PET-to-T1w transforms are not used for direct template registration.

Older ``desc-registration_petref`` files do not identify a reference strategy,
and transforms without source provenance cannot establish a match. Their motion
derivatives remain reusable; stages 2–4 run once to write the labelled references
and sidecars. Native references for different strategies coexist. Transforms
and normalized PET represent the latest settings for each acquisition and target.
Dynamic references from earlier versions that lack motion-fit provenance are
regenerated from the selected HMC pair. A change to either member of that pair
also invalidates dependent registration and resampling results. Transforms
without ``PETReferenceSHA256`` require a one-time refit. If the raw PET image
changes under the same filename, regenerate its derivatives.

Template registration
---------------------

The new ``init_pet_template_reg_wf`` follows CATNIP's registration strategy:

* PETPrep always tries intensity center-of-mass initialization. It also tries
  header initialization when the PET field of view contains at least one voxel
  center from the original template brain mask. Principal-axis initialization
  requires identifiable axes in both images.
* ANTs rigid, affine, then SyN stages with mutual information, a four-level
  pyramid, winsorization, and no histogram matching.
* Candidate comparison on the fixed template brain mask, with the highest MI
  selected. Forward and inverse composite transforms and candidate scores are
  saved. Initialization and candidate comparison use the original brain mask.
* Only the SyN metric is restricted to the template brain mask dilated by 5 mm.
  Dilation uses a Euclidean sphere in physical space, accounting for the template
  voxel geometry. The extra margin retains background around the cortical
  boundary. Rigid and affine registration remain unmasked.

Even with initial overlap, registration can lose all usable samples.
If ANTs reports that all samples mapped outside the moving image or that the
joint probability distribution summed to zero, PETPrep excludes that initialization
and scores the remaining candidates. The ``desc-registration_pet.json`` report
records the reason in ``Error`` and a null ``MutualInformation`` for the failed
candidate. Other ANTs errors stop the workflow, as does a lack of usable candidates.

Inspect the registration overlay alongside the candidate scores. Similarity
scores alone do not establish anatomical accuracy. PETPrep does not yet check
the plausibility of the affine transform.

The PET-only default uses more conservative nonlinear settings:

* ``SyN[0.1,3,0.5]`` adds total displacement-field smoothing (previously
  ``SyN[0.1,3,0]``). The third parameter is an ANTs variance in voxel units.
* SyN image smoothing is ``3x2x1x0mm`` (previously ``3x2x1x0vox``).
* SyN iterations are ``200x100x50x0`` (previously ``200x100x50x25``), with
  shrink factors ``8x4x2x1``. Optimization stops at shrink factor 2; the final
  zero-iteration level represents the deformation on the full fixed-image grid
  for downstream resampling. ``--sloppy`` uses ``20x10x5x0`` iterations.

Rigid and affine settings and candidate selection retain the original recipe.
The finest optimized nonlinear scale is twice the fixed template voxel spacing
(2 mm for a 1 mm template). This does not change the output grid or smooth the
quantitative PET derivatives. These defaults are intended for comparison;
improved anatomical alignment still needs evaluation on representative data.

The existing sidecar checks detect changed ANTs or registration-mask settings and
rerun registration and resampling while retaining compatible motion and reference
derivatives. Older transforms without ``RegistrationMask`` metadata are refitted.
Subsequent runs with the same recipe reuse these stages as before. To compare
with earlier results, use a separate output directory and pass the previous
derivative datasets through ``--derivatives``, keeping ``--petref`` and
``--output-spaces`` the same. No additional registration flags are needed.

Motion and direct normalization transforms are composed when resampling the
original validated PET frames. Each template-space PET output therefore uses
one spatial interpolation of the quantitative frames. Reference construction
uses its own motion-corrected intermediate. Registration intensity processing
is not applied to quantitative PET output, and no Jacobian modulation is used.

Segmentation and TACs
---------------------

The same ``--seg`` names are accepted in the anatomical and PET-only workflows.
The processing mode determines how the segmentation is obtained:

.. list-table:: Segmentation sources
   :header-rows: 1
   :widths: 30 35 35

   * - ``--seg`` choice
     - Anatomical workflow
     - ``--pet-only`` workflow
   * - ``gtm``, ``brainstem``, ``thalamicNuclei``, ``hippocampusAmygdala``,
       ``wmparc`` (also ``wm``), ``aparcaseg``
     - Estimate from subject anatomy using the existing segmentation method.
     - Fetch the 1 mm segmentation and label table for the requested template.
       All six are available in ``MNI152NLin2009cAsym``.
   * - ``raphe``, ``limbic``
     - Estimate from subject anatomy.
     - Require matching TemplateFlow ``atlas-<name>`` resources in the output space.
   * - ``HOCPA``, ``Schaefer2018*``, ``MASSP20``,
       ``Buckner20117Networks``, ``Buckner201117Networks``, ``Diedrichsen2009``
     - Fetch the configured atlas and transform it to anatomical space.
     - Fetch the atlas image in each requested output space and its label table.

PET-only processing requires **both the image and label table from TemplateFlow**.
It does not run subject-specific segmentation tools or substitute package/file
resources. The local TemplateFlow cache remains supported. Accepting a ``--seg``
name does not imply that its resources have already been published for every
template.

Existing configured atlases retain their TemplateFlow atlas/description
selectors. PETPrep uses an atlas image in the requested output space. For
``Diedrichsen2009`` in ``MNI152NLin2009cAsym``, it can also map the published
``MNI152NLin6Asym`` atlas into the requested space using the TemplateFlow
inter-template transform and nearest-neighbor interpolation.
An explicit resource-level ``template`` in the atlas configuration can
identify a shared **label table**, since an index/name table has no spatial grid.
For HOCPA, the image comes from the requested template and the shared table is
``tpl-MNI152NLin6Asym_atlas-HOCPA_dseg.tsv`` in TemplateFlow. This handles the
HOCPA image in ``MNI152NLin2009cAsym``, which has no accompanying table in that
template's collection. Every image label must be represented in the table.
The ``desc-resources_seg-<name>_pet.json`` sidecar records the TemplateFlow
query, filename, and hash for each resource used with that segmentation.

For example, ``--pet-only --seg brainstem`` pairs
``tpl-MNI152NLin2009cAsym_res-01_seg-brainstem_dseg.nii.gz`` with
``tpl-MNI152NLin2009cAsym_seg-brainstem_dseg.tsv`` in the default output space.
Each non-background index in the table supplies a named TAC column.
The ``hippocampusAmygdala`` segmentation uses the same indices on both sides,
so each subregion's TAC pools its left and right voxels.

For cerebellar TACs, use ``--output-spaces MNI152NLin6Asym:res-1`` with
``--seg Buckner20117Networks`` (7 networks), ``--seg Buckner201117Networks``
(17 networks), or ``--seg Diedrichsen2009`` (34 lobular and deep nuclear
regions). The Buckner choices select the matching ``seg-7n`` or ``seg-17n``
image and label table.

For ``--seg MASSP20``, use the default ``MNI152NLin2009cAsym:res-1`` output
space. TemplateFlow currently provides this atlas only in ``MNI152NLin2009cAsym``.

Choose one segmentation per invocation. To extract TACs for another segmentation
from an existing PET-only run, keep the same PET reference and output space and
pass the previous derivatives. For example::

    petprep /data /out participant --pet-only --petref first5min --seg wmparc \
        --output-spaces MNI152NLin2009cAsym:res-1 --derivatives petprep=/out

The atlas image is sampled onto the output PET grid with nearest-neighbor
interpolation. PETPrep's existing TAC calculation and atlas morphometry helper
are reused. There is no subject cortical-ribbon mask in this branch.

In the PET section of the participant or session HTML report, open
**Template-space atlas alignment** to inspect the segmentation used to extract
the regional TACs. The figure opens on the normalized PET reference. Hover to
compare it with the TemplateFlow T1w image at the same slice locations. The
legend lists the index and name of each region present on the PET grid and uses
the atlas colors when its label table provides them. Each acquisition, atlas,
output space and resolution has its own figure, including runs without a
reference mask.

TACs contain one row per frame, including the original frame start/end times.
The implementation tracks image support separately from activity, so a true
zero concentration remains a valid observation. A region with any voxel outside
measured support in a frame receives ``n/a`` for that frame; absent atlas regions
also retain their columns as ``n/a``. The support image and coverage policy are
saved for review. Quantitative units and resolved, inherited BIDS metadata are
retained in the output sidecars.

The shared cubic PET resampler assumes finite input intensities. A NaN in an
input frame can propagate through the spline prefilter to distant voxels and
make TACs unavailable even in regions inside the field of view.

``morph.tsv`` reports **template-region volumes on the output grid**. These are
not estimates of individual anatomical volume or atrophy. Its sidecar records
``SubjectSpecific: false`` and the measurement space. Voxel-grid differences,
including ``res-native``, can change these discretized atlas volumes.

Reference regions
-----------------

Use the same ``--ref-mask-name`` presets or custom ``--ref-mask-index`` values as
in the :ref:`anatomical workflow <cli_refmask>`. PET-only masks describe template
anatomy. For example, to extract an inferior cerebellar reference TAC in the
default 1 mm ``MNI152NLin2009cAsym`` space::

    petprep /data /out participant --pet-only --petref twa \
        --seg Diedrichsen2009 --ref-mask-name inferiorcerebellum

PETPrep uses the Diedrichsen inferior and superior labels and the existing
8 mm smoothing rule. It restricts the result to cerebellar cortex labels
8 and 47 in TemplateFlow's ``seg-aparcaseg_dseg``. When the target is
``MNI152NLin6Asym``, the corresponding TemplateFlow transform can map the
cortex labels into that space. For GTM presets with a gray-matter threshold,
such as ``cerebellum`` or ``thalamus``, PETPrep fetches the template's
``label-GM_probseg``. Custom label lists use the selected segmentation directly.

PETPrep applies the preset on the atlas grid, then samples the binary mask
onto the PET grid with nearest-neighbor interpolation. It writes the mask,
its volume on the PET output grid, and one reference TAC per acquisition and
output space under ``pet/``. The reference TAC uses the same frame timing and
sampling-support rule as the regional TACs.

Reference filenames use ``label-<name>``. The JSON sidecars record the source
atlas. For example, ``--seg wmparc --ref-mask-name semiovale`` writes two pairs
of TAC and volume tables.

* Atlas regions use ``desc-preproc_seg-wmparc_tacs.tsv`` and ``seg-wmparc_morph.tsv``.
* The reference region uses ``label-semiovale_desc-preproc_tacs.tsv`` and
  ``label-semiovale_desc-ref_morph.tsv``.

Use distinct reference names to keep different custom masks for the same
acquisition, output space and resolution.

In the participant HTML report, open **Template-space reference mask** in the
PET section to inspect the mask used for the TAC. Hover over the image to
switch between the normalized PET reference and the TemplateFlow T1w image,
with the same mask outlined on both. The report includes a figure for each
acquisition, output space and resolution.

Outputs and current scope
-------------------------

The draft writes, for each target space:

* Quantitative ``desc-preproc_pet.nii.gz`` suitable for subsequent kinetic
  modeling in template space.
* The undilated TemplateFlow brain mask in ``anat/``, shared across acquisitions
  in each session. Its JSON sidecar records ``SubjectSpecific: false`` and the
  source mask's filename, query and SHA-256 digest. The mask retains the fixed
  template grid, so ``:res-native`` and ``:res-1`` share the same ``res-1`` mask.
* Atlas ``seg-<name>_dseg.nii.gz``, the label table, ``morph.tsv``, and
  ``desc-preproc_seg-<name>_tacs.tsv`` with metadata.
* Forward/inverse PET-reference-to-template composite transforms, registration
  candidate records, resource queries and hashes, a sampling-support image,
  and a PET/template overlay.

Acquisition entities, output space, segmentation where applicable, and numeric
resolution distinguish outputs. The PET-only writer extends NiPreps filename
patterns for PET-space atlas tables and resolution-specific outputs. The native
registration reference and per-frame HMC transforms are also retained.

Kinetic modeling itself remains a downstream step. This branch currently
requires full processing and volumetric standard output spaces. Individual
surfaces/CIFTI, PVC, and reuse of precomputed anatomical
derivatives are outside this draft. The existing anatomical workflow remains
the default when ``--pet-only`` is absent.

Kinetic modeling with PETSurfer-BIDS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For volumetric modeling with PETSurfer-BIDS 0.3.4, request
``MNI152NLin2009cAsym`` and run ``petsurfer-km`` with ``--no-surf``. Use one
resolution per analysis because this version selects the first matching PET
series and mask for a session. The volumetric step looks in ``anat/`` for a
whole-brain mask and resamples it to the PET grid. For example, the default
output for session ``test`` includes::

    sub-01/ses-test/anat/sub-01_ses-test_space-MNI152NLin2009cAsym_res-1_desc-brain_mask.nii.gz

PETPrep writes the whole-brain mask independently of ``--ref-mask-name``,
which selects a reference region for TAC extraction. The separate framewise
support image tracks PET coverage.

To add the mask to earlier PET-only outputs, rerun PETPrep with the original
options and output directory, adding ``--derivatives petprep=/out`` if ``/out``
is that same directory. PETPrep writes the mask even when it reuses the
registration and normalized PET.

Validation
----------

Tests cover PET-only subject selection and graph construction for 3D/4D data,
motion-derivative discovery and reuse with fresh working directories, application
of cached transforms before reference construction, incomplete/mismatched caches,
static references, template-space label/morphometry/TAC behavior, incomplete
support, exact resource queries, and initialization direction. ANTs-dependent
tests exercise real nonlinear registration and compare nonlinear-plus-motion
resampling against ``antsApplyTransforms`` with nontrivial image orientation.
A complete synthetic static PET-only run exercises derivative writing and a
second run with a different segmentation and fresh work directory. Tests verify
that reference estimation, ANTs registration, and PET/support resampling are
absent from the reused graph, and that changed settings invalidate the relevant
stages.
These tests check implementation contracts; representative PET/MRI datasets
are still needed to assess registration accuracy and regional TAC bias.
