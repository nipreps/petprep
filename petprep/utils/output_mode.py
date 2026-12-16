"""Keep anatomical and direct PET preprocessing in distinct derivative datasets."""

import json
import re
from errno import EEXIST, ENOTEMPTY
from pathlib import Path
from tempfile import TemporaryDirectory

import toml


class OutputModeError(ValueError):
    """The output dataset cannot be used for the requested processing mode."""


def _anat_mode(path: Path) -> str:
    """Distinguish PET-only template masks from participant anatomy."""
    if path.name.endswith('.nii.gz'):
        path = path.with_suffix('').with_suffix('.json')
    if path.match('*_space-*_res-*_desc-brain_mask.json'):
        try:
            metadata = json.loads(path.read_text())
        except (OSError, ValueError):
            return 'PET+MRI'
        match metadata:
            case {'SubjectSpecific': False, 'Resources': {'mask': {'Source': 'TemplateFlow'}}}:
                return 'PET-only'
    return 'PET+MRI'


def _normalized_pet_mode(sidecar: Path) -> str | None:
    """Recognize the direct or anatomical transformation recorded for normalized PET."""
    try:
        metadata = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(metadata, dict):
        return None
    if 'PETReferenceStrategy' in metadata and 'RegistrationSources' in metadata:
        return 'PET-only'
    sources = metadata.get('Sources')
    if isinstance(sources, str):
        sources = [sources]
    if isinstance(sources, list) and any(
        re.search(r'_from-(?:T[12]w|anat)_to-|_from-petref_to-(?:T[12]w|anat)_', source)
        for source in sources
        if isinstance(source, str)
    ):
        return 'PET+MRI'
    return None


def _existing_modes(root: Path) -> set[str]:
    """Identify outputs written before PETPrep recorded a dataset-wide mode."""
    modes = set()
    has_derivatives = any(root.glob('sub-*.html'))
    for prefix in ('sub-*/', 'sub-*/ses-*/'):
        for config_file in root.glob(f'{prefix}log/*/petprep.toml'):
            has_derivatives = True
            try:
                workflow = toml.load(config_file).get('workflow')
            except (OSError, ValueError):
                continue
            if isinstance(workflow, dict) and isinstance(workflow.get('pet_only', False), bool):
                # Earlier PETPrep configurations predate the pet_only option.
                modes.add('PET-only' if workflow.get('pet_only', False) else 'PET+MRI')

        # Run logs are sometimes omitted when sharing derivatives. Recognize
        # mode-specific outputs, including provenance in a standalone PET sidecar.
        for path in root.glob(f'{prefix}anat/sub-*'):
            modes.add(_anat_mode(path))
            if len(modes) == 2:
                return modes
        if any(root.glob(f'{prefix}pet/*_space-T[12]w_*')):
            modes.add('PET+MRI')
        if any(root.glob(f'{prefix}pet/*_desc-support_probseg.nii*')) or any(
            root.glob(f'{prefix}figures/*_desc-petnorm_pet.svg')
        ):
            modes.add('PET-only')
        for sidecar in root.glob(f'{prefix}pet/*_space-*_desc-preproc_pet.json'):
            if mode := _normalized_pet_mode(sidecar):
                modes.add(mode)
        if len(modes) == 2:
            return modes
        has_derivatives |= any(root.glob(f'{prefix}pet/sub-*')) or any(
            root.glob(f'{prefix}figures/sub-*')
        )

    citation = root / 'logs' / 'CITATION.md'
    if citation.is_file() and not modes:
        try:
            text = citation.read_text()
        except (OSError, UnicodeError):
            text = ''
        if 'PET-only' in text:
            modes.add('PET-only')
        elif 'Results included in this manuscript come from preprocessing' in text:
            modes.add('PET+MRI')
        has_derivatives = True
    if has_derivatives and not modes:
        modes.add('unknown')
    return modes


def ensure_output_mode(root: Path, *, pet_only: bool) -> None:
    """Claim the resolved derivative root before any workflow writes outputs."""
    mode = 'PET-only' if pet_only else 'PET+MRI'
    marker = root / 'logs' / 'workflow-mode'
    existing = set()
    if not marker.exists():
        existing = _existing_modes(root)
        if not existing or existing == {mode}:
            marker.parent.mkdir(parents=True, exist_ok=True)
            # Rename a nonempty directory so competing runs cannot replace a
            # published mode or observe an incomplete marker. Works without links.
            with TemporaryDirectory(dir=marker.parent) as tmpdir:
                pending = Path(tmpdir) / 'mode'
                pending.mkdir()
                (pending / mode).touch()
                try:
                    pending.rename(marker)
                except OSError as exc:
                    if exc.errno not in (EEXIST, ENOTEMPTY):
                        raise
    if marker.is_dir():
        existing = {known for known in ('PET+MRI', 'PET-only') if (marker / known).is_file()}
    if existing != {mode}:
        reason = (
            f'{root} contains {" and ".join(sorted(existing))} derivatives.'
            if existing and existing <= {'PET+MRI', 'PET-only'}
            else f'Could not verify which workflow produced the existing derivatives in {root}.'
        )
        raise OutputModeError(
            f'{reason} Choose a separate output directory for {mode}. To reuse derivatives, '
            'supply their directory with --derivatives.'
        )
