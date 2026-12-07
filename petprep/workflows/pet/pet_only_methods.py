"""Methods text for PET-only preprocessing and template-space measurements."""

from ...utils.atlas import TEMPLATEFLOW_SEGMENTATIONS, atlas_citation, load_atlas_config


def motion_description(
    nvols,
    *,
    enabled,
    reused=False,
    first_frame=0,
    fwhm=None,
    initial_frame='auto',
    fixed_frame=False,
    subsample_threshold=None,
    memory_policy='auto',
):
    """Describe the motion model actually used for this PET acquisition."""
    if nvols == 1:
        return (
            'The static PET acquisition contained a single frame and used an identity transform.'
        )
    if not enabled:
        return (
            'Head-motion correction was disabled. Each PET frame was assigned an identity '
            'transform.'
        )
    if reused:
        return (
            'The within-run PET motion reference and the framewise head-motion transforms '
            'were reused from existing derivatives.'
        )

    text = (
        "For dynamic PET acquisitions requiring motion estimation, FreeSurfer's "
        '`mri_robust_template` [@fs_template; @mri_robust_template] estimated '
        'rigid-body head motion (three translations and three rotations) relative to a '
        'within-run PET reference. '
    )
    smoothing = f'Gaussian-smoothed ({fwhm:g} mm FWHM) and ' if fwhm else ''
    text += (
        f'For motion estimation, the PET frames were {smoothing}thresholded at 20% of '
        'their robust intensity range. '
    )
    if first_frame:
        text += (
            f'Motion estimation began at frame {first_frame + 1} (counting from 1). '
            'Earlier frames received the transform of the first frame included in the fit. '
        )
    initial = (
        'the frame with the highest total uptake among the included frames'
        if initial_frame in (None, 'auto')
        else f'frame {int(initial_frame) + 1} of the included frames'
    )
    text += f'The fit was initialized with {initial}.'
    if fixed_frame:
        text += ' The initial frame was held fixed during registration.'
    if subsample_threshold is not None:
        text += f' The spatial subsampling threshold was {subsample_threshold} voxels.'
    if memory_policy == 'off':
        text += ' Automatic HMC memory safeguards were disabled (`--hmc-memory-policy off`).'
    return text


def reference_description(strategy, nvols, *, motion_enabled, reused=False):
    """Identify the actual registration reference, including single-frame and identity paths."""
    frames = 'motion-corrected PET frames' if motion_enabled else 'PET frames'
    if nvols == 1:
        reference = 'the single PET frame'
    elif strategy == 'template' and motion_enabled:
        reference = 'the within-run motion reference'
    elif strategy == 'sum':
        reference = f'the sum of the {frames}'
    elif strategy == 'first5min':
        reference = (
            f'an average of the {frames} weighted by their overlap with the first 5 minutes '
            '(0–300 s on the BIDS frame time axis)'
        )
    else:  # With motion correction disabled, the within-run reference is itself a TWA.
        reference = f'a frame-duration-weighted average of all {frames}'
    if reused:
        return f'The previously generated registration reference ({reference}) was reused.'
    return f'The PET registration reference was {reference}.'


def resampling_description(*, reused=False):
    """Describe the quantitative PET output and the framewise map of sampling support."""
    if reused:
        return (
            'The normalized PET series and its framewise sampling-support map were reused '
            'from matching derivatives.'
        )
    return (
        'The framewise transforms were composed with the PET-to-template transform to '
        'resample each original PET frame once onto the output grid using cubic spline '
        'interpolation. A map of finite source voxels was resampled for each frame with '
        'linear interpolation to track measured PET coverage.'
    )


def atlas_description(seg: str) -> str:
    """Describe the published labels, regional measurements, and frame coverage rule."""
    atlas = load_atlas_config().get(seg)
    if atlas:
        name = atlas['description'].rstrip('.')
    else:
        resource = TEMPLATEFLOW_SEGMENTATIONS.get(seg, seg)
        name = {
            'gtm': 'FreeSurfer geometric transfer matrix (GTM) segmentation',
            'brainstem': 'FreeSurfer brainstem substructure atlas',
            'thalamicNuclei': 'FreeSurfer thalamic nuclei atlas',
            'hippocampusAmygdala': (
                'FreeSurfer segmentation of hippocampal subfields and amygdala nuclei'
            ),
            'aparcaseg': 'FreeSurfer cortical and subcortical segmentation (aparc+aseg)',
            'wmparc': 'FreeSurfer wmparc white matter parcellation',
        }.get(resource, 'template atlas')
    citation = atlas_citation(seg)
    return (
        f'The regional labels came from the {name} (`{seg}`)'
        f'{" " + citation if citation else ""}. '
        'TemplateFlow supplied the segmentation image and label table [@templateflow]. '
        'The labels were sampled on the normalized PET grid using nearest-neighbor '
        'interpolation. Mean activity within each region was calculated for each frame '
        'to obtain regional time-activity curves (TACs). Values were recorded as missing '
        'for absent regions and for frames without complete sampling support for a region. '
        'Regional volumes were measured from the template labels on the PET output grid.'
    )


def reference_region_description(seg: str, region: str, definition: dict, *, custom: bool) -> str:
    """Describe the exact reference-mask recipe selected for this workflow."""
    indices = ', '.join(map(str, definition['refmask_indices']))
    if custom:
        description = (
            f'The `{region}` reference mask combined the user-selected labels {indices} '
            f'from the `{seg}` template segmentation.'
        )
    elif 'superior_indices' in definition:
        cortex = ', '.join(map(str, definition['cerebellar_cortex_indices']))
        description = (
            f'The `{region}` reference mask used the inferior and superior partitions '
            f'of the `{seg}` atlas [@baker2017inferior]. Both partitions were smoothed '
            f'with a Gaussian kernel ({definition["smooth_fwhm_mm"]} mm FWHM). Cerebellar '
            f'cortex voxels (labels {cortex} in the template FreeSurfer aparc+aseg '
            'segmentation [@fischl2002]) were retained where the inferior weight '
            'exceeded the superior weight.'
        )
    else:
        labels = 'the cortical labels' if region == 'neocortex' else f'labels {indices}'
        description = (
            f'The predefined `{region}` reference mask combined {labels} '
            f'from the `{seg}` template segmentation.'
        )
        if region == 'semiovale':
            description += (
                ' The centrum semiovale white matter mask used a template-space adaptation '
                'of the reference region described by Khattar et al. '
                '[@doi:10.1177/0271678X261441071].'
            )

    if radius := definition.get('erode_by_voxels'):
        description += f' The mask was eroded with a {radius}-voxel-radius sphere.'
    if excluded := definition.get('exclude_indices'):
        excluded_labels = ', '.join(map(str, excluded))
        radius = definition.get('dilate_by_voxels')
        dilation = f'dilated by {radius} voxels and ' if radius else ''
        description += (
            f' The exclusion mask (labels {excluded_labels}) was {dilation}'
            'subtracted from the reference mask.'
        )
    if volume := definition.get('target_volume_ml'):
        description += (
            f' After Gaussian smoothing ({definition["smooth_fwhm_mm"]} mm FWHM), '
            f'the highest-weight voxels within the mask were selected with a target volume '
            f'of {volume} mL.'
        )
    if threshold := definition.get('gm_prob_threshold'):
        description += (
            ' Only voxels whose gray matter probability was at least '
            f'{threshold} in the TemplateFlow gray matter map (`label-GM_probseg`) were retained.'
        )
    return (
        f'{description} The binary mask was sampled from the atlas grid onto the normalized '
        'PET grid using nearest-neighbor interpolation. Mask volume was measured on this grid. '
        'Mean activity within the mask was extracted for each frame with complete coverage '
        'to obtain the reference TAC.'
    )
