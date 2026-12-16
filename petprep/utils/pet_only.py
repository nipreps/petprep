"""Resource and image preparation for direct PET normalization."""

from pathlib import Path

import nibabel as nb
import numpy as np


def collect_pet_only_derivatives(pet_file, derivatives):
    """Find a motion reference/transform pair using PETPrep's derivative queries.

    Keep the pair from one derivative dataset. An unrelated or partial dataset
    must not replace a complete pair, and acquisitions without optional BIDS
    entities must not match derivatives belonging to a different acquisition.
    """
    from petprep.utils.bids import collect_derivatives, extract_entities

    entities = extract_entities(pet_file)
    for entity in (
        'session',
        'task',
        'acquisition',
        'ceagent',
        'tracer',
        'reconstruction',
        'run',
        'direction',
        'echo',
        'part',
    ):
        entities.setdefault(entity, None)
    complete = {}
    incomplete = {}
    for directory in (derivatives or {}).values():
        cache = collect_derivatives(derivatives_dir=directory, entities=entities)
        reference = cache.get('hmc_petref')
        transforms = cache.get('transforms', {}).get('hmc')
        pair = {'hmc_petref': reference, 'transforms': {'hmc': transforms}}
        if reference and transforms:
            complete = pair
        elif reference or transforms:
            incomplete = pair
    return complete or incomplete


def select_motion_derivatives(precomputed, nvols):
    """Validate cached motion outputs before omitting estimation from the graph."""
    import nitransforms as nt

    def single(value, label):
        if isinstance(value, (list, tuple)):
            if len(value) > 1:
                raise ValueError(f'Ambiguous precomputed {label}: {value}')
            value = value[0] if value else None
        return value

    reference = single(precomputed.get('hmc_petref'), 'HMC reference')
    transforms = single(precomputed.get('transforms', {}).get('hmc'), 'HMC transforms')
    if (reference is None) != (transforms is None):
        raise ValueError(
            'PET-only motion reuse requires both desc-hmc_petref and '
            'from-orig_to-petref motion transforms from the same derivative dataset.'
        )
    if reference is None:
        return None, None
    image = nb.load(reference)
    if image.ndim != 3:
        raise ValueError(f'The precomputed HMC reference must be 3D: {reference}')
    try:
        matrices = np.asarray(nt.linear.load(transforms, fmt='itk').matrix)
    except ValueError as exc:
        raise ValueError(f'Invalid precomputed HMC transforms in {transforms}: {exc}') from exc
    # A single affine is (4, 4); a motion mapping is (nframes, 4, 4).
    count = 1 if matrices.ndim == 2 else matrices.shape[0]
    if count != nvols:
        raise ValueError(
            f'Precomputed HMC transform count ({count}) does not match '
            f'the number of PET frames ({nvols}): {transforms}'
        )
    if not np.isfinite(matrices).all():
        raise ValueError(f'Precomputed HMC transforms must be finite: {transforms}')
    return str(reference), str(transforms)


def template_resolution(specification):
    """Return the fixed TemplateFlow grid even when PET keeps its native spacing."""
    resolution = specification.get('res', 1)
    return 1 if resolution == 'native' else int(resolution)


def template_resources(template, specification):
    """Describe the fixed registration images independently of any segmentation."""
    common = {
        'resolution': template_resolution(specification),
        'cohort': specification.get('cohort'),
        'space': None,
    }
    queries = {
        'template': {
            **common,
            'suffix': 'T1w',
            'desc': None,
            'atlas': None,
            'extension': '.nii.gz',
        },
        'mask': {
            **common,
            'suffix': 'mask',
            'desc': 'brain',
            'atlas': None,
            'extension': '.nii.gz',
        },
    }
    resources = {
        name: {'source': 'templateflow', 'template': template, 'query': query}
        for name, query in queries.items()
    }
    return resources


def file_sha256(path):
    """Hash a derivative or template resource without loading it into memory."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _templateflow_file(resource, *, fallback_template=None):
    """Find a resource and record the exact query and file that supplied it."""
    from petprep.utils.atlas import TemplateFlowResourceNotFound, _resolve_resource

    if fallback_template:
        try:
            path = _resolve_resource(resource['template'], resource, refresh_if_missing=False)
        except TemplateFlowResourceNotFound:
            resource = {**resource, 'template': fallback_template}
            path = _resolve_resource(fallback_template, resource)
    else:
        path = _resolve_resource(resource['template'], resource)

    return path, {
        'Source': 'TemplateFlow',
        'Query': {**resource['query'], 'template': resource['template']},
        'Filename': Path(path).name,
        'SHA256': file_sha256(path),
    }


def _warp_template_labels(image, source_space, target_space, reference, output):
    """Apply the published source-to-target nonlinear mapping to discrete labels."""
    from nipype.interfaces.ants import ApplyTransforms

    transform, metadata = _templateflow_file(
        {
            'template': target_space,
            'query': {'from': source_space, 'mode': 'image', 'suffix': 'xfm', 'extension': '.h5'},
        }
    )
    result = ApplyTransforms(
        dimension=3,
        input_image=image,
        reference_image=reference,
        transforms=[transform],
        interpolation='NearestNeighbor',
        float=True,
        num_threads=1,
        output_image=str(Path.cwd() / output),
    ).run()
    return result.outputs.output_image, metadata


def resolve_resources(template, specification, segmentation):
    """Resolve the output template, mask and matching TemplateFlow dseg image/TSV pair."""
    import pandas as pd

    from petprep.utils.atlas import templateflow_atlas_resources
    from petprep.utils.pet_only import (
        _templateflow_file,
        _warp_template_labels,
        template_resources,
    )

    spec = dict(specification)
    resources = template_resources(template, spec)
    resources.update(templateflow_atlas_resources(segmentation, template, spec))
    # The cerebellar atlas is distributed in MNI6. Only transfer it to 2009c
    # with the published inter-template warp, and only outside cohort spaces.
    use_mni6 = (
        segmentation == 'Diedrichsen2009'
        and template == 'MNI152NLin2009cAsym'
        and spec.get('cohort') is None
    )
    paths = {}
    records = {}
    for name, resource in resources.items():
        fallback = None
        if use_mni6 and name in ('segmentation', 'labels'):
            if name == 'labels' and records['segmentation']['Query']['template'] != template:
                resource = {**resource, 'template': 'MNI152NLin6Asym'}
            else:
                fallback = 'MNI152NLin6Asym'
        try:
            paths[name], records[name] = _templateflow_file(resource, fallback_template=fallback)
        except ValueError as exc:
            query = {**resource['query'], 'template': resource['template']}
            raise ValueError(
                f'PET-only {name} unavailable for space {template}, --seg {segmentation}. '
                f'TemplateFlow query: {query}. Install or publish the matching '
                f'resource in TemplateFlow; PET-only mode does not estimate subject-specific '
                f'segmentations or use label tables from outside TemplateFlow. {exc}'
            ) from exc

    images = {name: nb.load(paths[name]) for name in ('template', 'mask', 'segmentation')}
    for name, img in images.items():
        data = np.asanyarray(img.dataobj)
        if img.ndim != 3 or not np.isfinite(data).all() or not np.any(data):
            raise ValueError(f'{name} must be a finite, nonempty 3D image.')
        if name == 'segmentation':
            atlas_indices = np.unique(data)
            if not np.equal(atlas_indices, np.rint(atlas_indices)).all():
                raise ValueError('The TemplateFlow atlas must contain discrete integer labels.')
    fixed, mask = images['template'], images['mask']
    if fixed.shape != mask.shape or not np.allclose(fixed.affine, mask.affine):
        raise ValueError('The template and its brain mask must share a grid.')
    labels = pd.read_csv(paths['labels'], sep='\t')
    if not {'index', 'name'}.issubset(labels.columns):
        raise ValueError('TemplateFlow label tables must contain index and name columns.')
    indices = pd.to_numeric(labels['index'], errors='coerce').to_numpy()
    if (
        not np.isfinite(indices).all()
        or not np.equal(indices, np.rint(indices)).all()
        or labels['name'].isna().any()
    ):
        raise ValueError('Atlas label indices must be integers and names must be present.')
    if {'frame_start', 'frame_end'} & set(labels['name']):
        raise ValueError('Atlas names must not conflict with TAC timing column names.')
    if labels['index'].duplicated().any() or labels['name'].duplicated().any():
        raise ValueError('Atlas label indices and names must be unique.')
    unknown = set(atlas_indices) - set(indices) - {0}
    if unknown:
        raise ValueError(f'Atlas labels missing from its table: {sorted(unknown)}')
    source_space = records['segmentation']['Query']['template']
    if source_space != template:
        # Preset morphology is defined on the atlas's 1 mm grid even when
        # the final quantitative PET is sampled at a coarser resolution.
        reference = paths['template']
        if resources['template']['query']['resolution'] != 1:
            target = template_resources(template, {**spec, 'res': 1})['template']
            reference, records['segmentation_reference'] = _templateflow_file(target)
        paths['segmentation'], records['segmentation_transform'] = _warp_template_labels(
            paths['segmentation'], source_space, template, reference, 'target_dseg.nii.gz'
        )
        records['segmentation']['Interpolation'] = 'NearestNeighbor'
    provenance = {
        'Template': template,
        'RegistrationContrast': 'T1w',
        'Atlas': segmentation,
        'SegmentationSource': 'TemplateFlow',
        'Resources': records,
    }
    return paths['template'], paths['mask'], paths['segmentation'], paths['labels'], provenance


def prepare_refmask_resource(template, specification, resource, reference):
    """Align the auxiliary image required by a reference-mask preset to its atlas."""
    from nibabel.processing import resample_from_to

    from petprep.utils.pet_only import _templateflow_file, _warp_template_labels

    cohort = dict(specification).get('cohort')
    query = {
        'resolution': 1,
        'extension': '.nii.gz',
        'space': None,
        'cohort': cohort,
        'atlas': None,
        'desc': None,
    }
    fallback = None
    if resource == 'aparcaseg':
        query.update(segmentation='aparcaseg', suffix='dseg')
        if template == 'MNI152NLin6Asym' and cohort is None:
            fallback = 'MNI152NLin2009cAsym'
    elif resource == 'gm_probseg':
        query.update(label='GM', suffix='probseg')
    else:
        raise ValueError(f'Unknown PET-only reference-mask resource: {resource}')

    source, metadata = _templateflow_file(
        {'template': template, 'query': query}, fallback_template=fallback
    )
    source_space = metadata['Query']['template']
    image = nb.load(source)
    data = np.asanyarray(image.dataobj)
    if image.ndim != 3 or not np.isfinite(data).all() or not np.any(data):
        raise ValueError(f'TemplateFlow {resource} must be a finite, nonempty 3D image.')
    if resource == 'gm_probseg':
        if data.min() < 0 or data.max() > 1:
            raise ValueError('TemplateFlow GM probabilities must be between 0 and 1.')
    elif not np.equal(data, np.rint(data)).all():
        raise ValueError('TemplateFlow aparcaseg must contain discrete integer labels.')

    if source_space != template:
        aligned, metadata['Transform'] = _warp_template_labels(
            source, source_space, template, reference, 'aligned_aparcaseg.nii.gz'
        )
        metadata['Interpolation'] = 'NearestNeighbor'
        return aligned, metadata

    target = nb.load(reference)
    if image.shape == target.shape and np.allclose(image.affine, target.affine):
        metadata['Interpolation'] = 'None'
        return source, metadata

    order = 0 if resource == 'aparcaseg' else 1
    if order == 1:
        image = nb.Nifti1Image(np.asarray(data, dtype='float32'), image.affine)
    sampled = resample_from_to(image, (target.shape, target.affine), order=order)
    aligned = Path.cwd() / f'aligned_{resource}.nii.gz'
    sampled.to_filename(aligned)
    metadata['Interpolation'] = 'NearestNeighbor' if order == 0 else 'Linear'
    return str(aligned), metadata


def prepare_reference(pet_file, motion_reference, metadata, strategy):
    """Use PETPrep reference strategies on the motion-corrected series."""
    from petprep.workflows.pet.fit import (
        _extract_first5min_image,
        _extract_sum_image,
        _extract_twa_image,
    )

    if strategy == 'template':
        shape = nb.load(motion_reference).shape
        if len(shape) == 4 and shape[3] > 1:
            strategy = 'twa'  # HMC disabled: no within-run motion template exists.
    kwargs = {'pet_file': pet_file, 'output_dir': Path.cwd()}
    if strategy == 'template':
        result = motion_reference
    elif strategy == 'sum':
        result = _extract_sum_image(**kwargs)
    else:
        kwargs.update(
            frame_start_times=metadata.get('FrameTimesStart'),
            frame_durations=metadata.get('FrameDuration'),
        )
        if strategy == 'first5min':
            result = _extract_first5min_image(**kwargs)
        elif strategy == 'twa':
            result = _extract_twa_image(**kwargs)
        else:
            raise ValueError(f'Unsupported PET-only reference strategy: {strategy}')
    image = nb.load(result)
    if image.ndim == 4 and image.shape[3] == 1:
        out = Path.cwd() / 'petref.nii.gz'
        # Static PET may have a singleton frame. Keep its spatial units and transforms.
        nb.squeeze_image(image).to_filename(out)
        return str(out)
    return result


def identity_motion(pet_file):
    from petprep.workflows.pet.fit import _write_identity_xforms

    image = nb.load(pet_file)
    count = image.shape[3] if image.ndim == 4 else 1
    return str(_write_identity_xforms(count, Path.cwd() / 'motion.txt'))


def write_metadata(metadata):
    import json

    out = Path.cwd() / 'metadata.json'
    out.write_text(json.dumps(metadata))
    return str(out)


def read_metadata(in_file):
    import json

    return json.loads(Path(in_file).read_text())


def sampling_support(pet_file):
    """Separate measured image support from PET intensity, including genuine zeros."""
    image = nb.load(pet_file)
    out = Path.cwd() / 'support.nii.gz'
    support = np.isfinite(np.asanyarray(image.dataobj)).astype('uint8')
    nb.Nifti1Image(support, image.affine).to_filename(out)
    return str(out)


def template_segmentation(segmentation, reference, label_table, space):
    """Sample discrete atlas labels on the output grid and reuse atlas morphometry."""
    from nibabel.processing import resample_from_to

    from petprep.utils.segmentation import atlas_segmentation_to_morph

    target = nb.load(reference)
    source = nb.load(segmentation)
    sampled = resample_from_to(source, (target.shape[:3], target.affine), order=0)
    out = Path.cwd() / 'template_dseg.nii.gz'
    nb.Nifti1Image(np.rint(sampled.get_fdata()).astype('int32'), target.affine).to_filename(out)
    morph, meta = atlas_segmentation_to_morph(str(out), label_table)
    meta.update(
        MeasurementSpace=space,
        SubjectSpecific=False,
        Description='Template atlas region volumes on the PET output grid; '
        'these are not individual anatomical volume estimates.',
    )
    return str(out), morph, meta
