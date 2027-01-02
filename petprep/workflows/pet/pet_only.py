"""Experimental PET-only preprocessing using the requested standard spaces."""

import json
import sys

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from nireports.interfaces.reporting.base import SimpleBeforeAfterRPT
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from niworkflows.interfaces.header import ValidateImage

from ... import config
from ...data import load as load_data
from ...interfaces.confounds import FramewiseDisplacement, FSLMotionParams
from ...interfaces.motion import MotionPlot
from ...interfaces.pet_only import PETOnlyDataSink
from ...interfaces.reference_mask import ExtractRefRegion
from ...interfaces.reports import (
    AboutSummary,
    AtlasROIsReport,
    PETOnlySummary,
    PETReferenceMaskReport,
    SubjectSummary,
)
from ...interfaces.resampling import ResampleSeries
from ...utils.misc import estimate_pet_mem_usage
from ...utils.pet_only import (
    collect_pet_only_derivatives,
    identity_motion,
    prepare_reference,
    prepare_refmask_resource,
    read_metadata,
    resolve_resources,
    sampling_support,
    select_motion_derivatives,
    template_resolution,
    template_segmentation,
    write_metadata,
)
from ...utils.pet_only_reuse import (
    find_reference,
    find_target_derivatives,
    reference_metadata,
    registration_metadata,
    resampling_metadata,
)
from ...utils.reference_mask import mask_to_stats, reference_mask_segmentation_name
from .apply import init_pet_volumetric_resample_wf
from .hmc import init_pet_hmc_wf, plan_hmc_resource_policy
from .normalization import init_pet_template_reg_wf, registration_description
from .outputs import init_ds_hmc_wf, init_ds_petref_wf
from .pet_only_methods import (
    atlas_description,
    cached_motion_description,
    reference_description,
    reference_region_description,
    resampling_description,
)
from .ref_tacs import resample_mask_to_pet
from .tacs import init_pet_tacs_wf

_COVERAGE_POLICY = 'n/a when any voxel in a region lacks measured support in that frame'
_ACQUISITION_ENTITIES = ('task', 'acquisition', 'ceagent', 'tracer', 'reconstruction', 'run')


def _function(function, inputs, outputs, name, **node_options):
    return pe.Node(
        niu.Function(
            function=function,
            input_names=inputs,
            output_names=outputs,
            imports=['from pathlib import Path', 'import nibabel as nb', 'import numpy as np'],
        ),
        name=name,
        **node_options,
    )


def _sink(source, name, *, datatype='pet', **entities):
    return pe.Node(
        PETOnlyDataSink(
            base_directory=str(config.execution.petprep_dir),
            source_file=source,
            datatype=datatype,
            **entities,
        ),
        name=name,
        run_without_submitting=True,
    )


def _cached_workflow(name, inputs, outputs):
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=inputs), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=list(outputs)), name='outputnode')
    for field, value in outputs.items():
        setattr(outputnode.inputs, field, value)
    workflow.add_nodes([inputnode, outputnode])
    return workflow


def init_pet_only_hmc_wf(*, pet_file, metadata, precomputed=None, name='pet_motion_wf'):
    """Stage 1: estimate or reuse PETPrep's native motion reference and transforms."""
    workflow = Workflow(name=name)
    nvols, mem_gb = estimate_pet_mem_usage(pet_file)
    threads = config.nipype.omp_nthreads
    motion_reference = motion_xfm = None
    motion_enabled = nvols > 1 and not config.workflow.hmc_off
    if motion_enabled:
        motion_reference, motion_xfm = select_motion_derivatives(precomputed or {}, nvols)
    elif precomputed:
        config.loggers.workflow.info(
            'PET Stage 1: Ignoring precomputed motion correction for static PET or --hmc-off.'
        )
    validate = pe.Node(ValidateImage(in_file=pet_file), name='validate_pet')
    buffer = pe.Node(
        niu.IdentityInterface(fields=['motion_reference', 'motion_xfm']), name='motion_buffer'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['pet_file', 'motion_reference', 'motion_xfm']),
        name='outputnode',
    )
    if motion_xfm:
        workflow.__desc__ = cached_motion_description(motion_xfm) + '\n\n'
        config.loggers.workflow.info(
            'PET Stage 1: Found head motion correction transforms and petref - skipping Stage 1'
        )
        config.loggers.workflow.info('Reusing HMC reference: %s', motion_reference)
        config.loggers.workflow.info('Reusing HMC transforms: %s', motion_xfm)
        buffer.inputs.motion_reference = motion_reference
        buffer.inputs.motion_xfm = motion_xfm
    elif motion_enabled:
        config.loggers.workflow.info('PET Stage 1: Adding motion correction workflow')
        if config.workflow.hmc_memory_policy == 'auto':
            policy = plan_hmc_resource_policy(
                pet_file,
                start_time=config.workflow.hmc_start_time,
                frame_durations=metadata.get('FrameDuration'),
                frame_start_times=metadata.get('FrameTimesStart'),
                fixed_frame=config.workflow.hmc_fix_frame,
            )
        else:
            policy = {
                'planned_memory_gb': mem_gb['filesize'],
                'fixed_frame': config.workflow.hmc_fix_frame,
                'subsample_threshold': None,
            }
        hmc = init_pet_hmc_wf(
            mem_gb=max(mem_gb['filesize'], policy['planned_memory_gb']),
            omp_nthreads=threads,
            start_time=config.workflow.hmc_start_time,
            frame_durations=metadata.get('FrameDuration'),
            frame_start_times=metadata.get('FrameTimesStart'),
            fwhm=config.workflow.hmc_fwhm,
            initial_frame=config.workflow.hmc_init_frame,
            fixed_frame=policy['fixed_frame'],
            subsample_threshold=policy['subsample_threshold'],
            memory_policy=config.workflow.hmc_memory_policy,
        )
        ds_hmc = init_ds_hmc_wf(
            bids_root=config.execution.bids_dir, output_dir=config.execution.petprep_dir
        )
        ds_hmc.inputs.inputnode.source_files = [pet_file]
        ds_ref = init_ds_petref_wf(
            bids_root=config.execution.bids_dir,
            output_dir=config.execution.petprep_dir,
            desc='hmc',
        )
        ds_ref.inputs.inputnode.source_files = [pet_file]
        workflow.connect(
            [
                (validate, hmc, [('out_file', 'inputnode.pet_file')]),
                (
                    hmc,
                    ds_hmc,
                    [
                        ('outputnode.xforms', 'inputnode.xforms'),
                        ('outputnode.motion_metadata', 'inputnode.motion_metadata'),
                    ],
                ),
                (hmc, ds_ref, [('outputnode.petref', 'inputnode.petref')]),
                (ds_hmc, buffer, [('outputnode.xforms', 'motion_xfm')]),
                (ds_ref, buffer, [('outputnode.petref', 'motion_reference')]),
            ]
        )
    else:
        config.loggers.workflow.info('PET Stage 1: Using identity motion transforms')
        workflow.__desc__ = (
            'The static PET acquisition contained a single frame and used an identity transform.'
            if nvols == 1
            else 'Head-motion correction was disabled. Each PET frame was assigned '
            'an identity transform.'
        ) + '\n\n'
        identity = _function(identity_motion, ['pet_file'], ['transforms'], 'identity_motion')
        reference = _function(
            prepare_reference,
            ['pet_file', 'motion_reference', 'metadata', 'strategy'],
            ['petref'],
            'motion_reference',
        )
        reference.inputs.metadata = metadata
        reference.inputs.strategy = 'twa'
        workflow.connect(
            [
                (validate, identity, [('out_file', 'pet_file')]),
                (
                    validate,
                    reference,
                    [('out_file', 'pet_file'), ('out_file', 'motion_reference')],
                ),
                (reference, buffer, [('petref', 'motion_reference')]),
                (identity, buffer, [('transforms', 'motion_xfm')]),
            ]
        )

    workflow.connect(validate, 'out_file', outputnode, 'pet_file')
    workflow.connect(buffer, 'motion_reference', outputnode, 'motion_reference')
    workflow.connect(buffer, 'motion_xfm', outputnode, 'motion_xfm')
    return workflow


def init_pet_only_reference_wf(*, pet_file, metadata, cached=None, name='pet_reference_wf'):
    """Stage 2: prepare the registration reference and report native motion correction."""
    workflow = Workflow(name=name)
    nvols, mem_gb = estimate_pet_mem_usage(pet_file)
    motion_enabled = nvols > 1 and not config.workflow.hmc_off
    workflow.__desc__ = (
        reference_description(
            config.workflow.petref,
            nvols,
            motion_enabled=motion_enabled,
            reused=bool(cached),
        )
        + '\n\n'
    )
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['pet_file', 'motion_reference', 'motion_xfm']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['petref', 'reference_settings']), name='outputnode'
    )
    settings = _function(
        reference_metadata,
        ['metadata', 'strategy', 'hmc_off', 'motion_reference', 'motion_xfm'],
        ['settings'],
        'reference_settings',
    )
    settings.inputs.metadata = metadata
    settings.inputs.strategy = config.workflow.petref
    settings.inputs.hmc_off = config.workflow.hmc_off
    workflow.add_nodes([inputnode])

    # The report and frame-based registration references share the native resampling.
    if motion_enabled or (not cached and config.workflow.petref != 'template'):
        corrected = pe.Node(
            ResampleSeries(mode='constant', num_threads=config.nipype.omp_nthreads),
            name='motion_corrected',
            mem_gb=mem_gb['resampled'],
        )
        workflow.connect(inputnode, 'pet_file', corrected, 'in_file')
        workflow.connect(inputnode, 'motion_reference', corrected, 'ref_file')
        workflow.connect(inputnode, 'motion_xfm', corrected, 'transforms')

    if motion_enabled:
        workflow.connect(inputnode, 'motion_reference', settings, 'motion_reference')
        workflow.connect(inputnode, 'motion_xfm', settings, 'motion_xfm')
        motion_params = pe.Node(FSLMotionParams(), name='motion_params')
        fdisp = pe.Node(FramewiseDisplacement(), name='fdisp')
        report = pe.Node(MotionPlot(), name='motion_report', mem_gb=mem_gb['motion_report'])
        ds_report = _sink(pet_file, 'ds_report_motion', desc='hmc', suffix='pet')
        ds_report.inputs.datatype = 'figures'
        workflow.connect(
            [
                (
                    inputnode,
                    motion_params,
                    [('motion_reference', 'petref_file'), ('motion_xfm', 'xfm_file')],
                ),
                (motion_params, fdisp, [('out_file', 'in_file')]),
                (inputnode, report, [('pet_file', 'original_pet')]),
                (corrected, report, [('out_file', 'corrected_pet')]),
                (fdisp, report, [('out_file', 'fd_file')]),
                (report, ds_report, [('svg_file', 'in_file')]),
            ]
        )

    workflow.connect(settings, 'settings', outputnode, 'reference_settings')
    if cached:
        config.loggers.workflow.info(
            'PET Stage 2: Reusing %s registration reference: %s',
            config.workflow.petref,
            cached,
        )
        outputnode.inputs.petref = cached
        return workflow
    config.loggers.workflow.info(
        'PET Stage 2: Building the %s registration reference',
        config.workflow.petref,
    )
    reference = _function(
        prepare_reference,
        ['pet_file', 'motion_reference', 'metadata', 'strategy'],
        ['petref'],
        'reference',
    )
    reference.inputs.metadata = metadata
    reference.inputs.strategy = config.workflow.petref
    ds_ref = init_ds_petref_wf(
        bids_root=config.execution.bids_dir,
        output_dir=config.execution.petprep_dir,
        desc=config.workflow.petref,
    )
    ds_ref.inputs.inputnode.source_files = [pet_file]
    workflow.connect(
        [
            (inputnode, reference, [('motion_reference', 'motion_reference')]),
            (settings, ds_ref, [('settings', 'ds_petref.meta_dict')]),
            (reference, ds_ref, [('petref', 'inputnode.petref')]),
            (ds_ref, outputnode, [('outputnode.petref', 'petref')]),
        ]
    )
    if config.workflow.petref == 'template':
        workflow.connect(inputnode, 'pet_file', reference, 'pet_file')
    else:
        workflow.connect(corrected, 'out_file', reference, 'pet_file')
    return workflow


def init_pet_only_prepare_wf(
    *, pet_file, metadata, precomputed=None, reference_cache=None, name='pet_prepare_wf'
):
    """Share motion fitting across targets and prepare or reuse the PET reference."""
    workflow = Workflow(name=name)
    motion = init_pet_only_hmc_wf(pet_file=pet_file, metadata=metadata, precomputed=precomputed)
    reference = init_pet_only_reference_wf(
        pet_file=pet_file, metadata=metadata, cached=reference_cache
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['pet_file', 'petref', 'motion_xfm', 'reference_settings']),
        name='outputnode',
    )
    workflow.connect(
        [
            (
                motion,
                reference,
                [
                    ('outputnode.pet_file', 'inputnode.pet_file'),
                    ('outputnode.motion_reference', 'inputnode.motion_reference'),
                    ('outputnode.motion_xfm', 'inputnode.motion_xfm'),
                ],
            ),
            (
                motion,
                outputnode,
                [('outputnode.pet_file', 'pet_file'), ('outputnode.motion_xfm', 'motion_xfm')],
            ),
            (
                reference,
                outputnode,
                [
                    ('outputnode.petref', 'petref'),
                    ('outputnode.reference_settings', 'reference_settings'),
                ],
            ),
        ]
    )
    return workflow


def _brain_mask_metadata(provenance, space):
    """Keep the original template mask independent of PET acquisition and atlas choice."""
    mask = provenance['Resources']['mask']
    return {
        'SubjectSpecific': False,
        'SpatialReference': space,
        'Sources': [mask['Filename']],
        'Resources': {'mask': mask},
    }


def _with_atlas_source_space(provenance, metadata):
    """Report the template that supplied the atlas, including a selected cohort."""
    query = provenance['Resources']['segmentation']['Query']
    space = query['template']
    if query.get('cohort') is not None:
        space += f'+{query["cohort"]}'
    return {**metadata, 'AtlasSourceSpace': space}


def _refmask_metadata(mask_metadata, tac_metadata, provenance, gm_probseg=None, aparcaseg=None):
    """Record the atlas, spatial transforms and auxiliary image used to define the mask."""
    from petprep.workflows.pet.pet_only import _with_atlas_source_space

    resources = dict(provenance['Resources'])
    if gm_probseg is not None:
        resources['gm_probseg'] = gm_probseg
    if aparcaseg is not None:
        resources['aparcaseg'] = aparcaseg
    region = _with_atlas_source_space(provenance, {**mask_metadata, 'Resources': resources})
    return (
        {**region, 'SubjectSpecific': False},
        {**tac_metadata, **region, 'ReferenceMaskSubjectSpecific': False},
    )


def init_pet_only_refmask_wf(*, pet_file, reference, metadata, name='pet_refmask_wf'):
    """Apply the reference-region recipe on the atlas grid and measure it on the PET grid."""
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=['segmentation', 'provenance', 'pet_file', 'support', 'metadata']
        ),
        name='inputnode',
    )
    template, spec = reference.space, reference.spec
    space = template + (f'+{spec["cohort"]}' if 'cohort' in spec else '')
    region = config.workflow.ref_mask_name
    seg = config.workflow.seg
    preset_seg = reference_mask_segmentation_name(seg)
    config_path = load_data('reference_mask/config.json')
    extract = pe.Node(
        ExtractRefRegion(
            segmentation_type=preset_seg, region_name=region, config_file=str(config_path)
        ),
        name='extract_refregion',
    )
    if config.workflow.ref_mask_index is not None:
        indices = list(config.workflow.ref_mask_index)
        extract.inputs.override_indices = indices
        definition = {'refmask_indices': indices}
    else:
        definition = json.loads(config_path.read_text())[preset_seg][region]
    workflow.__desc__ = (
        reference_region_description(
            seg, region, definition, custom=config.workflow.ref_mask_index is not None
        )
        + '\n\n'
    )

    sidecars = _function(
        _refmask_metadata,
        ['mask_metadata', 'tac_metadata', 'provenance', 'gm_probseg', 'aparcaseg'],
        ['mask', 'tac'],
        'refmask_metadata',
    )
    sidecars.inputs.mask_metadata = {
        'Atlas': seg,
        'ReferenceRegion': region,
        'ReferenceMaskDefinition': definition,
        'MeasurementSpace': space,
    }
    sidecars.inputs.tac_metadata = {
        **metadata,
        'ExtractionSpace': space,
        'CoveragePolicy': _COVERAGE_POLICY,
    }
    required = []
    if definition.get('gm_prob_threshold', 0) > 0:
        required.append(('gm_probseg', 'gm_probseg'))
    if 'cerebellar_cortex_indices' in definition:
        required.append(('aparcaseg', 'aparcaseg_file'))
    for auxiliary, field in required:
        prepare = _function(
            prepare_refmask_resource,
            ['template', 'specification', 'resource', 'reference'],
            ['aligned_file', 'provenance'],
            f'prepare_{auxiliary}',
            run_without_submitting=True,
            mem_gb=1.5 if auxiliary == 'aparcaseg' else 0.5,
        )
        prepare.inputs.template = template
        prepare.inputs.specification = spec
        prepare.inputs.resource = auxiliary
        workflow.connect(inputnode, 'segmentation', prepare, 'reference')
        workflow.connect(prepare, 'aligned_file', extract, field)
        workflow.connect(prepare, 'provenance', sidecars, auxiliary)

    sample = _function(
        resample_mask_to_pet, ['mask_file', 'pet_file'], ['out_file'], 'sample_refmask'
    )
    morph = _function(mask_to_stats, ['mask_file', 'mask_name'], ['out_file'], 'make_morphtsv')
    morph.inputs.mask_name = region
    tacs = init_pet_tacs_wf(name='pet_ref_tacs_wf', resample_to_segmentation=False)
    # Match the anatomical workflow. The label identifies the reference region,
    # and the sidecars record the atlas used to define it.
    entities = {
        'space': space,
        'resolution': spec.get('res', 1),
        'label': region,
        'allowed_entities': ('label',),
    }
    ds_mask = _sink(
        pet_file,
        'ds_refmask',
        desc='ref',
        suffix='mask',
        extension='.nii.gz',
        compress=True,
        **entities,
    )
    table_entities = {**entities, 'extension': '.tsv', 'check_hdr': False}
    ds_morph = _sink(pet_file, 'ds_ref_morph', desc='ref', suffix='morph', **table_entities)
    ds_tac = _sink(pet_file, 'ds_ref_tacs', desc='preproc', suffix='tacs', **table_entities)
    outputnode = pe.Node(niu.IdentityInterface(fields=['refmask']), name='outputnode')
    workflow.connect([
        (inputnode, extract, [('segmentation', 'seg_file')]),
        (inputnode, sidecars, [('provenance', 'provenance')]),
        (extract, sample, [('refmask_file', 'mask_file')]),
        (inputnode, sample, [('pet_file', 'pet_file')]),
        (sample, morph, [('out_file', 'mask_file')]),
        # The one-row morph table also provides the index/name lookup for the binary mask.
        (morph, tacs, [('out_file', 'inputnode.dseg_tsv')]),
        (sample, tacs, [('out_file', 'inputnode.segmentation')]),
        (inputnode, tacs, [
            ('pet_file', 'inputnode.pet_file'), ('support', 'inputnode.support'),
            ('metadata', 'inputnode.metadata'),
        ]),
        (sample, ds_mask, [('out_file', 'in_file')]),
        (sample, outputnode, [('out_file', 'refmask')]),
        (morph, ds_morph, [('out_file', 'in_file')]),
        (tacs, ds_tac, [('outputnode.timeseries', 'in_file')]),
        (sidecars, ds_mask, [('mask', 'meta_dict')]),
        (sidecars, ds_morph, [('mask', 'meta_dict')]),
        (sidecars, ds_tac, [('tac', 'meta_dict')]),
    ])  # fmt:skip
    return workflow


def init_pet_only_target_wf(
    *,
    pet_file,
    metadata,
    reference,
    name,
    registration_cache=None,
    resampling_cache=None,
    write_brain_mask=True,
):
    """Stages 3–6: normalize, resample, and measure atlas and reference regions."""
    workflow = Workflow(name=name)
    template = reference.space
    spec = reference.spec
    space = template + (f'+{spec["cohort"]}' if 'cohort' in spec else '')
    resolution = spec.get('res', 1)
    threads = config.nipype.omp_nthreads
    _, mem_gb = estimate_pet_mem_usage(pet_file)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['pet_file', 'petref', 'motion_xfm', 'reference_settings']),
        name='inputnode',
    )
    resources = _function(
        resolve_resources,
        ['template', 'specification', 'segmentation'],
        ['template', 'mask', 'segmentation', 'labels', 'provenance'],
        'resources',
        # Fetch shared files serially. The cerebellar atlas can require a nonlinear warp.
        run_without_submitting=True,
        mem_gb=1.5 if config.workflow.seg == 'Diedrichsen2009' else 0.2,
    )
    resources.inputs.template = template
    resources.inputs.specification = spec
    resources.inputs.segmentation = config.workflow.seg

    # PETSurfer-BIDS looks in anat/ and resamples the mask to each PET grid.
    # Export the undilated fixed mask even when registration and PET are reused.
    if write_brain_mask:
        ds_brain_mask = _sink(
            pet_file,
            'ds_brain_mask',
            datatype='anat',
            dismiss_entities=_ACQUISITION_ENTITIES,
            space=space,
            resolution=template_resolution(spec),
            desc='brain',
            suffix='mask',
            compress=True,
        )
        workflow.connect([
            (resources, ds_brain_mask, [
                ('mask', 'in_file'),
                (('provenance', _brain_mask_metadata, space), 'meta_dict'),
            ]),
        ])  # fmt:skip

    # Stage 3 replaces PET-to-anatomical coregistration with direct normalization.
    if registration_cache:
        config.loggers.workflow.info(
            'PET Stage 3: Found matching registration to %s (res-%s) - skipping Stage 3',
            space,
            resolution,
        )
        registration = _cached_workflow(
            'pet_template_reg_wf',
            ['petref', 'template', 'template_mask'],
            {
                'petref2template_xfm': registration_cache['forward'],
                'template2petref_xfm': registration_cache['inverse'],
                'warped_petref': registration_cache['warped'],
            },
        )
        registration.__desc__ = registration_description(
            template, spec, reused=True, sloppy=config.execution.sloppy
        )
    else:
        config.loggers.workflow.info(
            'PET Stage 3: Adding PET-to-template registration for %s (res-%s)', space, resolution
        )
        registration = init_pet_template_reg_wf(
            omp_nthreads=threads,
            sloppy=config.execution.sloppy,
            template=template,
            specification=spec,
        )

    # Stage 4 applies the composed motion and normalization transforms once.
    if resampling_cache:
        config.loggers.workflow.info(
            'PET Stage 4: Found matching normalized PET and support in %s (res-%s) '
            '- skipping Stage 4',
            space,
            resolution,
        )
        resample = _cached_workflow(
            'pet_volumetric_resample_wf',
            ['pet_file'],
            {
                'pet_file': resampling_cache['pet'],
                'resampling_reference': resampling_cache['pet'],
            },
        )
        support_resample = _cached_workflow(
            'support_resample_wf',
            ['pet_file'],
            {
                'pet_file': resampling_cache['support'],
            },
        )
    else:
        config.loggers.workflow.info(
            'PET Stage 4: Adding PET and sampling-support resampling to %s (res-%s)',
            space,
            resolution,
        )
        resample = init_pet_volumetric_resample_wf(
            mem_gb=mem_gb, omp_nthreads=threads, direct=True
        )
        resample.inputs.inputnode.resolution = resolution
        support_source = _function(
            sampling_support, ['pet_file'], ['out_file'], 'sampling_support'
        )
        support_resample = init_pet_volumetric_resample_wf(
            mem_gb=mem_gb, omp_nthreads=threads, direct=True, name='support_resample_wf'
        )
        support_resample.inputs.inputnode.resolution = resolution
        support_resample.get_node('resample').inputs.order = 1
        support_resample.get_node('resample').inputs.prefilter = False
        workflow.connect(
            [
                (inputnode, resample, [('pet_file', 'inputnode.pet_file')]),
                (inputnode, support_source, [('pet_file', 'pet_file')]),
                (support_source, support_resample, [('out_file', 'inputnode.pet_file')]),
            ]
        )
        for sampler in (resample, support_resample):
            workflow.connect([
                (inputnode, sampler, [
                    ('petref', 'inputnode.pet_ref_file'),
                    ('motion_xfm', 'inputnode.motion_xfm'),
                ]),
                (resources, sampler, [
                    ('template', 'inputnode.target_ref_file'),
                    ('mask', 'inputnode.target_mask'),
                ]),
                (registration, sampler, [
                    ('outputnode.petref2template_xfm', 'inputnode.petref2target_xfm'),
                ]),
            ])  # fmt:skip

    # Stage 5 uses PETPrep's atlas morphometry and TAC extraction components.
    config.loggers.workflow.info(
        'PET Stage 5: Adding %s atlas morphometry and TAC extraction in %s (res-%s)',
        config.workflow.seg,
        space,
        resolution,
    )
    labels = _function(
        template_segmentation,
        ['segmentation', 'reference', 'label_table', 'space'],
        ['segmentation', 'morph', 'morph_metadata'],
        'template_segmentation',
    )
    labels.inputs.space = space
    metadata_file = _function(write_metadata, ['metadata'], ['out_file'], 'metadata')
    metadata_file.inputs.metadata = metadata
    tacs = init_pet_tacs_wf(resample_to_segmentation=False)
    # Cached stages are independent in the graph. Keep their methods in processing order.
    workflow.__desc__ = '\n\n'.join(
        (
            registration.__desc__,
            resampling_description(reused=bool(resampling_cache)),
            atlas_description(config.workflow.seg),
            '',
        )
    )
    registration.__desc__ = None  # Already included in this target's methods.

    if config.workflow.ref_mask_name:
        config.loggers.workflow.info(
            'PET Stage 6: Generating %s reference mask from %s in %s (res-%s)',
            config.workflow.ref_mask_name,
            config.workflow.seg,
            space,
            resolution,
        )
        refmask = init_pet_only_refmask_wf(
            pet_file=pet_file, reference=reference, metadata=metadata
        )
        refmask_overlay = pe.Node(
            PETReferenceMaskReport(before_label='Normalized PET', after_label=f'{space} T1w'),
            name='refmask_overlay',
        )
        ds_refmask_overlay = _sink(
            pet_file,
            'ds_refmask_overlay',
            space=space,
            resolution=resolution,
            label=config.workflow.ref_mask_name,
            allowed_entities=('label',),
            desc='templateref',
            suffix='pet',
        )
        ds_refmask_overlay.inputs.datatype = 'figures'
        workflow.connect([
            (resources, refmask, [
                ('segmentation', 'inputnode.segmentation'), ('provenance', 'inputnode.provenance'),
            ]),
            (resample, refmask, [('outputnode.pet_file', 'inputnode.pet_file')]),
            (support_resample, refmask, [('outputnode.pet_file', 'inputnode.support')]),
            (metadata_file, refmask, [('out_file', 'inputnode.metadata')]),
            (registration, refmask_overlay, [('outputnode.warped_petref', 'before')]),
            (resources, refmask_overlay, [('template', 'after')]),
            (refmask, refmask_overlay, [('outputnode.refmask', 'wm_seg')]),
            (refmask_overlay, ds_refmask_overlay, [('out_report', 'in_file')]),
        ])  # fmt:skip
    else:
        config.loggers.workflow.info(
            'PET Stage 6: Reference mask generation skipped in %s (res-%s)', space, resolution
        )
    workflow.connect(
        [
            (inputnode, registration, [('petref', 'inputnode.petref')]),
            (
                resources,
                registration,
                [('template', 'inputnode.template'), ('mask', 'inputnode.template_mask')],
            ),
            (resources, labels, [('segmentation', 'segmentation'), ('labels', 'label_table')]),
            (resample, labels, [('outputnode.resampling_reference', 'reference')]),
            (resample, tacs, [('outputnode.pet_file', 'inputnode.pet_file')]),
            (support_resample, tacs, [('outputnode.pet_file', 'inputnode.support')]),
            (labels, tacs, [('segmentation', 'inputnode.segmentation')]),
            (resources, tacs, [('labels', 'inputnode.dseg_tsv')]),
            (metadata_file, tacs, [('out_file', 'inputnode.metadata')]),
        ]
    )
    entities = {'space': space, 'resolution': resolution}
    atlas_entities = {**entities, 'seg': config.workflow.seg, 'allowed_entities': ('seg',)}
    ds_pet = _sink(
        pet_file,
        'ds_pet',
        suffix='pet',
        desc='preproc',
        extension='.nii.gz',
        compress=True,
        SkullStripped=False,
        **entities,
    )
    ds_seg = _sink(
        pet_file, 'ds_seg', suffix='dseg', extension='.nii.gz', compress=True, **atlas_entities
    )
    ds_labels = _sink(
        pet_file, 'ds_labels', suffix='dseg', extension='.tsv', check_hdr=False, **atlas_entities
    )
    ds_morph = _sink(
        pet_file, 'ds_morph', suffix='morph', extension='.tsv', check_hdr=False, **atlas_entities
    )
    tac_metadata = {**metadata, 'ExtractionSpace': space, 'CoveragePolicy': _COVERAGE_POLICY}
    ds_tacs = _sink(
        pet_file,
        'ds_tacs',
        suffix='tacs',
        desc='preproc',
        extension='.tsv',
        check_hdr=False,
        **atlas_entities,
    )
    ds_support = _sink(
        pet_file,
        'ds_support',
        suffix='probseg',
        desc='support',
        extension='.nii.gz',
        compress=True,
        **entities,
    )
    ds_forward = _sink(
        pet_file,
        'ds_forward',
        suffix='xfm',
        extension='.h5',
        mode='image',
        **{'from': 'petref', 'to': space},
    )
    ds_inverse = _sink(
        pet_file,
        'ds_inverse',
        suffix='xfm',
        extension='.h5',
        mode='image',
        **{'from': space, 'to': 'petref'},
    )
    # Different target resolutions can yield different estimates; keep transforms distinct.
    ds_forward.inputs.resolution = resolution
    ds_inverse.inputs.resolution = resolution
    ds_registration = _sink(
        pet_file,
        'ds_registration',
        suffix='pet',
        desc='registration',
        extension='.json',
        check_hdr=False,
        **entities,
    )
    ds_warped_ref = _sink(
        pet_file,
        'ds_warped_ref',
        suffix='petref',
        desc=config.workflow.petref,
        extension='.nii.gz',
        compress=True,
        SkullStripped=False,
        **entities,
    )
    report_metadata = _function(read_metadata, ['in_file'], ['metadata'], 'report_metadata')
    provenance_file = _function(write_metadata, ['metadata'], ['out_file'], 'provenance')
    ds_resources = _sink(
        pet_file,
        'ds_resources',
        suffix='pet',
        desc='resources',
        extension='.json',
        check_hdr=False,
        **atlas_entities,
    )
    overlay = pe.Node(SimpleBeforeAfterRPT(before_label='PET', after_label=space), name='overlay')
    ds_overlay = _sink(pet_file, 'ds_overlay', suffix='pet', desc='petnorm', **entities)
    ds_overlay.inputs.datatype = 'figures'
    atlas_overlay = pe.Node(
        AtlasROIsReport(atlas_name=config.workflow.seg, template_space=space),
        name='atlas_overlay',
        mem_gb=1.5,
    )
    ds_atlas_overlay = _sink(
        pet_file, 'ds_atlas_overlay', suffix='pet', desc='templateatlas', **atlas_entities
    )
    ds_atlas_overlay.inputs.datatype = 'figures'
    workflow.connect(
        [
            (labels, ds_seg, [('segmentation', 'in_file')]),
            (resources, ds_labels, [('labels', 'in_file')]),
            (labels, ds_morph, [('morph', 'in_file'), ('morph_metadata', 'meta_dict')]),
            (tacs, ds_tacs, [('outputnode.timeseries', 'in_file')]),
            (
                resources,
                ds_tacs,
                [(('provenance', _with_atlas_source_space, tac_metadata), 'meta_dict')],
            ),
            (resources, provenance_file, [('provenance', 'metadata')]),
            (provenance_file, ds_resources, [('out_file', 'in_file')]),
            (resources, ds_resources, [('provenance', 'meta_dict')]),
            (registration, overlay, [('outputnode.warped_petref', 'before')]),
            (resources, overlay, [('template', 'after')]),
            (overlay, ds_overlay, [('out_report', 'in_file')]),
            (registration, atlas_overlay, [('outputnode.warped_petref', 'petref_image')]),
            (resources, atlas_overlay, [('template', 't1w_image'), ('labels', 'dseg_tsv')]),
            (labels, atlas_overlay, [('segmentation', 'segmentation')]),
            (atlas_overlay, ds_atlas_overlay, [('out_file', 'in_file')]),
        ]
    )
    if not registration_cache or not resampling_cache:
        registration_sources = _function(
            registration_metadata,
            [
                'petref',
                'fixed_image',
                'fixed_mask',
                'reference_settings',
                'space',
                'res',
                'sloppy',
            ],
            ['metadata'],
            'registration_sources',
        )
        registration_sources.inputs.space = space
        registration_sources.inputs.res = resolution
        registration_sources.inputs.sloppy = config.execution.sloppy
        workflow.connect(
            [
                (
                    inputnode,
                    registration_sources,
                    [('petref', 'petref'), ('reference_settings', 'reference_settings')],
                ),
                (
                    resources,
                    registration_sources,
                    [('template', 'fixed_image'), ('mask', 'fixed_mask')],
                ),
            ]
        )
    if not registration_cache:
        workflow.connect(
            [
                (registration, ds_forward, [('outputnode.petref2template_xfm', 'in_file')]),
                (registration, ds_inverse, [('outputnode.template2petref_xfm', 'in_file')]),
                (registration, ds_warped_ref, [('outputnode.warped_petref', 'in_file')]),
                (registration, ds_registration, [('outputnode.report', 'in_file')]),
                (registration, report_metadata, [('outputnode.report', 'in_file')]),
                (report_metadata, ds_registration, [('metadata', 'meta_dict')]),
                (registration_sources, ds_forward, [('metadata', 'meta_dict')]),
                (registration_sources, ds_inverse, [('metadata', 'meta_dict')]),
                (registration_sources, ds_warped_ref, [('metadata', 'meta_dict')]),
            ]
        )
    if not resampling_cache:
        resampling_sources = _function(
            resampling_metadata,
            ['pet_file', 'transform', 'registration', 'metadata'],
            ['metadata'],
            'resampling_sources',
        )
        resampling_sources.inputs.pet_file = pet_file
        resampling_sources.inputs.metadata = metadata
        if registration_cache:
            resampling_sources.inputs.transform = registration_cache['forward']
        else:
            workflow.connect(ds_forward, 'out_file', resampling_sources, 'transform')
        workflow.connect(
            [
                (resample, ds_pet, [('outputnode.pet_file', 'in_file')]),
                (support_resample, ds_support, [('outputnode.pet_file', 'in_file')]),
                (registration_sources, resampling_sources, [('metadata', 'registration')]),
                (resampling_sources, ds_pet, [('metadata', 'meta_dict')]),
                (resampling_sources, ds_support, [('metadata', 'meta_dict')]),
            ]
        )
    return workflow


def init_pet_only_wf(*, pet_file, precomputed=None, write_brain_masks=True):
    from .base import _get_wf_name

    workflow = Workflow(name=_get_wf_name(pet_file, 'petonly'))
    metadata = config.execution.layout.get_metadata(pet_file)
    summary = pe.Node(
        PETOnlySummary(
            source_file=pet_file,
            metadata=metadata,
            template_spaces=config.workflow.spaces.get_spaces(),
            petref_strategy=config.workflow.petref,
        ),
        name='summary',
        mem_gb=config.DEFAULT_MEMORY_MIN_GB,
        run_without_submitting=True,
    )
    ds_summary = _sink(pet_file, 'ds_report_summary', desc='summary', suffix='pet')
    ds_summary.inputs.datatype = 'figures'
    workflow.connect(summary, 'out_report', ds_summary, 'in_file')

    reference_cache = find_reference(
        pet_file,
        metadata,
        precomputed,
        config.execution.derivatives,
        config.workflow.petref,
        config.workflow.hmc_off,
    )
    prepare = init_pet_only_prepare_wf(
        pet_file=pet_file,
        metadata=metadata,
        precomputed=precomputed,
        reference_cache=reference_cache,
    )
    mask_grids = set()
    for index, reference in enumerate(config.workflow.spaces.references):
        registration_cache, resampling_cache = find_target_derivatives(
            pet_file,
            metadata,
            reference_cache,
            config.execution.derivatives,
            reference.space,
            reference.spec,
            config.workflow.petref,
            config.workflow.hmc_off,
            config.execution.sloppy,
        )
        # res-native and res-1 use the same fixed anatomical template.
        grid = (reference.space, reference.spec.get('cohort'), template_resolution(reference.spec))
        target = init_pet_only_target_wf(
            pet_file=pet_file,
            metadata=metadata,
            reference=reference,
            name=f'target_{index}_wf',
            registration_cache=registration_cache,
            resampling_cache=resampling_cache,
            write_brain_mask=write_brain_masks and grid not in mask_grids,
        )
        mask_grids.add(grid)
        workflow.connect(
            [
                (
                    prepare,
                    target,
                    [
                        ('outputnode.pet_file', 'inputnode.pet_file'),
                        ('outputnode.petref', 'inputnode.petref'),
                        ('outputnode.motion_xfm', 'inputnode.motion_xfm'),
                        ('outputnode.reference_settings', 'inputnode.reference_settings'),
                    ],
                )
            ]
        )
    return workflow


def init_pet_only_subject_wf(*, subject_id, session_id=None):
    from ...utils.bids import collect_subject_data, extract_entities
    from ..base import _session_bids_filters, _stringify_sessions

    data = collect_subject_data(
        config.execution.bids_dir,
        subject_id,
        session_id=session_id,
        bids_filters=_session_bids_filters(session_id),
    )
    files = data['pet']
    if not files:
        raise ValueError(f'No PET data found for subject {subject_id}.')
    ses = _stringify_sessions(session_id)
    workflow = Workflow(name=f'sub_{subject_id}' + (f'_ses_{ses}' if ses else '') + '_wf')
    workflow.__desc__ = (
        f'PET acquisitions were preprocessed with PETPrep {config.environment.version} '
        '[@petprep] using the experimental PET-only workflow. The template T1-weighted '
        'image provided the anatomical reference.\n\n'
    )
    # Only one acquisition per session may write the shared anatomical masks.
    mask_sessions = set()
    for pet_file in files:
        pet_cache = collect_pet_only_derivatives(pet_file, config.execution.derivatives)
        session = extract_entities(pet_file).get('session')
        pet_wf = init_pet_only_wf(
            pet_file=pet_file,
            precomputed=pet_cache,
            write_brain_masks=session not in mask_sessions,
        )
        mask_sessions.add(session)
        workflow.add_nodes([pet_wf])
    summary = pe.Node(
        SubjectSummary(
            subject_id=subject_id,
            pet=files,
            t1w=[],
            t2w=[],
            std_spaces=config.workflow.spaces.get_spaces(),
            nstd_spaces=[],
        ),
        name='summary',
    )
    about = pe.Node(
        AboutSummary(version=config.environment.version, command=' '.join(sys.argv)), name='about'
    )
    subject_sink = _sink(files[0], 'ds_summary', suffix='pet', desc='subjectsummary')
    subject_sink.inputs.datatype = 'figures'
    dismiss = list(_ACQUISITION_ENTITIES)
    if not ses:
        dismiss.append('session')
    subject_sink.inputs.dismiss_entities = dismiss
    about_sink = _sink(files[0], 'ds_about', suffix='pet', desc='about')
    about_sink.inputs.datatype = 'figures'
    workflow.connect(summary, 'out_report', subject_sink, 'in_file')
    workflow.connect(about, 'out_report', about_sink, 'in_file')
    return workflow
