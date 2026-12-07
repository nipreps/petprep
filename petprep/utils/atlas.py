"""Helpers for template-driven atlas segmentations."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from functools import lru_cache
from importlib.resources import files as ir_files
from pathlib import Path
from typing import Any
from uuid import uuid4

from petprep.data import load as load_data

SUBJECT_SEGMENTATIONS = (
    'gtm',
    'brainstem',
    'thalamicNuclei',
    'hippocampusAmygdala',
    'wm',
    'aparcaseg',
    'raphe',
    'limbic',
)

# These TemplateFlow dseg images are distributed at resolution 01, with a
# resolution-independent TSV. PETPrep's historical white-matter choice is "wm".
TEMPLATEFLOW_SEGMENTATIONS = {
    'gtm': 'gtm',
    'brainstem': 'brainstem',
    'thalamicNuclei': 'thalamicNuclei',
    'hippocampusAmygdala': 'hippocampusAmygdala',
    'aparcaseg': 'aparcaseg',
    'wm': 'wmparc',
    'wmparc': 'wmparc',
}


def atlas_citation(segmentation: str) -> str:
    """Return a Pandoc citation for a published atlas or segmentation."""
    if segmentation.startswith('Schaefer2018'):
        return '[@schaefer2018]'
    return {
        'MASSP20': '[@massp20]',
        'HOCPA': '[@hocpa]',
        'Buckner20117Networks': '[@buckner2011]',
        'Buckner201117Networks': '[@buckner2011]',
        'Diedrichsen2009': '[@diedrichsen2009; @diedrichsen2011]',
        'gtm': '[@greve2016gtm]',
        'brainstem': '[@iglesias2015brainstem]',
        'thalamicNuclei': '[@iglesias2018thalamus]',
        'hippocampusAmygdala': '[@iglesias2015hippocampus; @saygin2017amygdala]',
        'aparcaseg': '[@desikan2006; @fischl2002]',
        'wmparc': '[@desikan2006; @fischl2002]',
    }.get(TEMPLATEFLOW_SEGMENTATIONS.get(segmentation, segmentation), '')


def segmentation_choices() -> list[str]:
    """The common --seg vocabulary, independent of the processing mode."""
    return [*SUBJECT_SEGMENTATIONS, 'wmparc', *sorted(load_atlas_config())]


@lru_cache
def load_atlas_config() -> dict[str, Any]:
    """Load atlas configuration bundled with *PETPrep*.

    The configuration maps atlas names to metadata describing the template,
    segmentation image and corresponding label table. Both files can be
    referenced as package data or retrieved from TemplateFlow.
    A resource-level ``template`` selects an explicitly shared label table.
    """

    config_file = ir_files('petprep.data.segmentation') / 'atlases.json'
    return json.loads(config_file.read_text())


def templateflow_atlas_resources(
    atlas_name: str, template: str, specification: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Describe PET-only resources for any supported segmentation name.

    Resolve published ``seg-<name>`` resources independently of their
    subject-specific implementations in the anatomical workflow.

    Atlas images must belong to the requested space. A label resource may name
    an explicit template that hosts the atlas's shared index/name table.
    """
    atlas = load_atlas_config().get(atlas_name)
    if atlas is None:
        if atlas_name in TEMPLATEFLOW_SEGMENTATIONS:
            selector = {'segmentation': TEMPLATEFLOW_SEGMENTATIONS[atlas_name]}
            image_query = {**selector, 'resolution': 1}
            label_query = {**selector, 'resolution': None}
        elif atlas_name in SUBJECT_SEGMENTATIONS:
            label_query = {'atlas': atlas_name}
            resolution = specification.get('res', 1)
            image_query = {
                **label_query,
                'resolution': 1 if resolution == 'native' else int(resolution),
            }
        else:
            raise ValueError(f'Unknown segmentation: {atlas_name}')
        atlas = {
            'segmentation': {
                'source': 'templateflow',
                'query': {**image_query, 'suffix': 'dseg', 'extension': '.nii.gz'},
            },
            'labels': {
                'source': 'templateflow',
                'query': {**label_query, 'suffix': 'dseg', 'extension': '.tsv'},
            },
        }

    resources = {}
    for name in ('segmentation', 'labels'):
        resource = deepcopy(atlas.get(name))
        if (
            not isinstance(resource, dict)
            or resource.get('source', 'templateflow') != 'templateflow'
        ):
            raise ValueError(
                f'PET-only --seg {atlas_name} requires TemplateFlow {name}; '
                'subject-specific, packaged, and external file resources are not used.'
            )
        query = resource.get('query')
        if not isinstance(query, dict):
            raise TypeError(f'PET-only --seg {atlas_name} is missing a TemplateFlow {name} query.')
        resource_template = resource.get('template', template)
        if name == 'segmentation':
            if resource_template != template or query.get('template', template) != template:
                raise ValueError('PET-only atlas images must use the requested output space.')
            query.update(space=None, cohort=specification.get('cohort'))
        elif 'template' not in resource:
            query['cohort'] = specification.get('cohort')
        resource.update(source='templateflow', template=resource_template)
        resources[name] = resource
    return resources


class TemplateFlowResourceNotFound(ValueError):
    """The TemplateFlow catalog contains no match for the requested resource."""


def _resolve_resource(
    template: str,
    resource: dict[str, Any],
    *,
    unique: bool = True,
    refresh_if_missing: bool = True,
) -> str:
    """Resolve a single atlas resource to a filesystem path."""

    source = resource.get('source', 'templateflow')
    if source == 'templateflow':
        import templateflow.api as tf
        from templateflow import update
        from templateflow.conf import TF_AUTOUPDATE

        query = {**resource.get('query', {}), 'template': resource.get('template', template)}
        result = tf.get(**query)
        # A newly published atlas may be absent from the client's bundled index.
        if not result and refresh_if_missing and TF_AUTOUPDATE:
            update(silent=True)
            result = tf.get(**query)
        if not result:
            raise TemplateFlowResourceNotFound(f'No files found for atlas resource: {resource}')
        if isinstance(result, (list, tuple)):
            if unique and len(result) != 1:
                raise ValueError(f'Ambiguous atlas resource ({len(result)} matches): {resource}')
            result = result[0]
        return str(result)

    if source == 'package':
        return str(load_data(resource['path']))

    if source == 'file':
        return str(Path(resource['path']).absolute())

    raise ValueError(f"Unsupported atlas source '{source}'")


def _materialize_resource(resource_path: str) -> str:
    """Copy a resolved resource into the current working directory."""

    src = Path(resource_path)
    try:
        src_parent = src.resolve().parent
        cwd = Path.cwd().resolve()
    except (OSError, RuntimeError):  # pragma: no cover - best-effort resolution
        src_parent = src.parent
        cwd = Path.cwd()

    if src_parent == cwd:
        return str(src)

    suffix = ''.join(src.suffixes)
    base = src.name[: -len(suffix)] if suffix else src.name
    dest = cwd / src.name

    if dest == src:
        return str(dest)

    if dest.exists():
        try:
            if dest.resolve() == src.resolve():
                return str(dest)
        except (OSError, RuntimeError):  # pragma: no cover - fallback to bytes comparison
            if dest.read_bytes() == src.read_bytes():
                return str(dest)
        dest = cwd / f'{base}_{uuid4().hex}{suffix}'

    shutil.copy2(src, dest)
    return str(dest)


def get_atlas_files(atlas_name: str) -> tuple[str, str]:
    """Return the segmentation and label files for a configured atlas."""

    # nipype's ``Function`` interface may serialize this function into a fresh
    # namespace that lacks the module-level globals, so import the loader here
    # to guarantee availability when executed in a worker process.
    from petprep.utils.atlas import (
        _materialize_resource,
        _resolve_resource,
        load_atlas_config,
    )

    atlas_config = load_atlas_config().get(atlas_name)
    if atlas_config is None:
        raise ValueError(f"Atlas '{atlas_name}' is not defined in the atlas configuration file")

    segmentation = atlas_config.get('segmentation')
    labels = atlas_config.get('labels')

    if not segmentation or not labels:
        raise ValueError(
            f"Atlas '{atlas_name}' must define both 'segmentation' and 'labels' entries "
            'in the configuration'
        )

    def _validate_nifti(image_path: str) -> None:
        """Ensure an atlas NIfTI image can be loaded."""
        import nibabel as nb

        try:
            nb.load(image_path)
        except Exception as exc:  # pragma: no cover - sanity check
            raise ValueError(f'Atlas file {image_path} is not a valid NIfTI image') from exc

    template = atlas_config['template']
    segmentation_resources = (
        segmentation if isinstance(segmentation, (list, tuple)) else [segmentation]
    )
    seg_file = None
    seg_errors: list[str] = []

    for seg_resource in segmentation_resources:
        try:
            # The anatomical workflow historically selects the first TemplateFlow match.
            seg_candidate = _resolve_resource(template, seg_resource, unique=False)
            _validate_nifti(seg_candidate)
            seg_candidate = _materialize_resource(seg_candidate)
        except ValueError as exc:
            seg_errors.append(str(exc))
            seg_candidate = None

        if seg_candidate:
            seg_file = seg_candidate
            break

    if seg_file is None:
        error_msg = (
            '; '.join(seg_errors) or f'No valid segmentation resources for atlas {atlas_name}'
        )
        raise ValueError(error_msg)

    label_file = _materialize_resource(_resolve_resource(template, labels, unique=False))
    return seg_file, label_file
