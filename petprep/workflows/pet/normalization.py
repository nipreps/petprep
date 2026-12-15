"""Direct PET-to-template ANTs registration, following CATNIP's candidate strategy."""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ...utils.pet_registration import (
    REGISTRATION_MASK_DILATION_MM,
    registration_initializations,
    registration_masks,
    select_registration,
)


def registration_parameters(sloppy=False):
    """The numerical ANTs recipe, also recorded for derivative reuse."""
    # Optimize SyN only at 8/4/2. The zero-iteration full-grid level represents
    # the resulting field on the fixed image grid for downstream resampling.
    return {
        'dimension': 3,
        'float': False,
        'random_seed': 14,
        'transforms': ['Rigid', 'Affine', 'SyN'],
        'transform_parameters': [(0.1,), (0.1,), (0.1, 3.0, 0.5)],
        'metric': ['MI'] * 3,
        'metric_weight': [1.0] * 3,
        'radius_or_number_of_bins': [32] * 3,
        'sampling_strategy': ['Regular'] * 3,
        'sampling_percentage': [0.25] * 3,
        'number_of_iterations': (
            [[20, 10, 5, 0]] * 3 if sloppy else [[1000, 500, 250, 100]] * 2 + [[200, 100, 50, 0]]
        ),
        'convergence_threshold': [1e-6] * 3,
        'convergence_window_size': [10] * 3,
        'shrink_factors': [[8, 4, 2, 1]] * 3,
        'smoothing_sigmas': [[3, 2, 1, 0]] * 3,
        'sigma_units': ['vox', 'vox', 'mm'],
        'use_histogram_matching': False,
        'winsorize_lower_quantile': 0.005,
        'winsorize_upper_quantile': 0.995,
        'write_composite_transform': True,
        'collapse_output_transforms': True,
        'output_transform_prefix': 'pet2template_',
        'output_warped_image': 'warped.nii.gz',
        'interpolation': 'Linear',
    }


def registration_description(template=None, specification=None, *, reused=False, sloppy=False):
    """Describe direct PET registration to the selected TemplateFlow target."""
    target = 'the standard T1-weighted template'
    citations = ['@templateflow']
    if template:
        spec = specification or {}
        resolution = spec.get('res', 1)
        cohort = f'cohort {spec["cohort"]}, ' if 'cohort' in spec else ''
        grid = (
            'res-1, with output at native PET voxel size'
            if resolution == 'native'
            else f'res-{resolution}'
        )
        target = f'the {template} T1-weighted template ({cohort}{grid})'
        if template in ('MNI152Lin', 'MNI152NLin6Asym', 'MNI152NLin2009cAsym'):
            citations.append(f'@{template.lower()}')
    target += f' [{"; ".join(citations)}]'
    method = 'ANTs rigid, affine, and symmetric diffeomorphic (SyN) registration [@ants]'
    text = (
        f'The PET reference was registered directly to {target} using {method} with '
        "mutual information. Following Granville Matheson's CATNIP strategy, registration was "
        'initialized from centers of mass, from headers when the fields of view overlapped, '
        'and from principal axes when identifiable. '
        'Among successful candidates, the highest mutual information within the template brain '
        'mask determined the selected transform. Rigid and affine registration used the full '
        'image. The SyN metric '
        f'was restricted to the template brain mask dilated by {REGISTRATION_MASK_DILATION_MM:g} '
        'mm. SyN used a total-field smoothing variance of 0.5 in voxel units. Optimization '
        'used shrink factors of 8, 4, and 2 with image smoothing of 3, 2, and 1 mm, '
        'respectively. The deformation field was represented on the full template grid.'
    )
    if sloppy:
        text += ' Each registration stage used the reduced iteration schedule (20, 10, 5, 0).'
    if reused:
        text += ' The resulting transforms and warped PET reference were reused in this analysis.'
    return text


def run_registration_candidate(
    fixed_image, moving_image, fixed_image_masks, initial_moving_transform, parameters, num_threads
):
    """Return ANTs outputs or a candidate-specific error for the selection node."""
    from logging import getLogger
    from pathlib import Path

    from nipype.interfaces.ants import Registration

    registration = Registration(
        fixed_image=fixed_image,
        moving_image=moving_image,
        fixed_image_masks=fixed_image_masks,
        initial_moving_transform=initial_moving_transform,
        num_threads=num_threads,
        verbose=True,
        terminal_output='allatonce',
        write_cmdline=True,
        **parameters,
    )
    result = registration.run(ignore_exception=True)
    runtime = result.runtime
    traceback = getattr(runtime, 'traceback', '')
    if runtime.returncode is None:
        raise RuntimeError(traceback or f'antsRegistration terminated with {runtime.returncode}')
    # ANTs can exit zero after a metric error, including after writing partial outputs.
    diagnostic = next(
        (
            line.strip()
            for stream in (runtime.stdout, runtime.stderr)
            for line in (stream or '').splitlines()
            if 'ITK ERROR:' in line
        ),
        '',
    )
    if diagnostic or traceback or runtime.returncode:
        if not diagnostic:
            diagnostic = (
                traceback.strip().splitlines()[-1]
                if traceback
                else f'ANTs exit code {runtime.returncode}'
            )
        getLogger('nipype.workflow').warning(
            'Failed %s: %s', Path(initial_moving_transform).stem, diagnostic
        )
        return None, None, None, diagnostic
    outputs = result.outputs
    return (
        outputs.composite_transform,
        outputs.inverse_composite_transform,
        outputs.warped_image,
        '',
    )


def init_pet_template_reg_wf(
    *, omp_nthreads=1, sloppy=False, name='pet_template_reg_wf', template=None, specification=None
):
    """Estimate one forward/inverse nonlinear pair from a PET reference to a template.

    The recipe follows CATNIP's MI rigid/affine/SyN strategy, with more
    conservative nonlinear regularization and spatial scales, without
    histogram matching. Only SyN is restricted to a template brain mask dilated
    by 5 mm. The original mask is used for initialization and candidate comparison.
    Only completed candidates with usable warped images enter the comparison.
    """
    workflow = Workflow(name=name)
    workflow.__desc__ = registration_description(template, specification, sloppy=sloppy)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['petref', 'template', 'template_mask']), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=['petref2template_xfm', 'template2petref_xfm', 'warped_petref', 'report']
        ),
        name='outputnode',
    )
    initialize = pe.Node(
        niu.Function(
            function=registration_initializations,
            input_names=['fixed_image', 'moving_image', 'fixed_mask'],
            output_names=['transforms', 'names'],
        ),
        name='initialize',
    )
    dilate_mask = pe.Node(
        niu.Function(
            function=registration_masks,
            input_names=['fixed_mask', 'radius_mm'],
            output_names=['fixed_image_masks'],
        ),
        name='dilate_mask',
    )
    dilate_mask.inputs.radius_mm = REGISTRATION_MASK_DILATION_MM
    register = pe.MapNode(
        niu.Function(
            function=run_registration_candidate,
            input_names=[
                'fixed_image',
                'moving_image',
                'fixed_image_masks',
                'initial_moving_transform',
                'parameters',
                'num_threads',
            ],
            output_names=[
                'composite_transform',
                'inverse_composite_transform',
                'warped_image',
                'error',
            ],
        ),
        iterfield=['initial_moving_transform'],
        name='register',
        n_procs=omp_nthreads,
        mem_gb=2,
    )
    register.inputs.parameters = registration_parameters(sloppy)
    register.inputs.num_threads = omp_nthreads
    select = pe.Node(
        niu.Function(
            function=select_registration,
            input_names=[
                'fixed_image',
                'fixed_mask',
                'warped_images',
                'forward',
                'inverse',
                'names',
                'errors',
            ],
            output_names=['forward', 'inverse', 'warped', 'report'],
        ),
        name='select',
    )
    workflow.connect(
        [
            (inputnode, register, [('petref', 'moving_image'), ('template', 'fixed_image')]),
            (inputnode, dilate_mask, [('template_mask', 'fixed_mask')]),
            (dilate_mask, register, [('fixed_image_masks', 'fixed_image_masks')]),
            (initialize, register, [('transforms', 'initial_moving_transform')]),
            (initialize, select, [('names', 'names')]),
            (inputnode, select, [('template', 'fixed_image'), ('template_mask', 'fixed_mask')]),
            (
                register,
                select,
                [
                    ('composite_transform', 'forward'),
                    ('inverse_composite_transform', 'inverse'),
                    ('warped_image', 'warped_images'),
                    ('error', 'errors'),
                ],
            ),
            (
                select,
                outputnode,
                [
                    ('forward', 'petref2template_xfm'),
                    ('inverse', 'template2petref_xfm'),
                    ('warped', 'warped_petref'),
                    ('report', 'report'),
                ],
            ),
        ]
    )
    workflow.connect(inputnode, 'petref', initialize, 'moving_image')
    workflow.connect(inputnode, 'template', initialize, 'fixed_image')
    workflow.connect(inputnode, 'template_mask', initialize, 'fixed_mask')
    return workflow
