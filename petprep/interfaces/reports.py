# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Interfaces to generate reportlets."""

import io
import logging
import os
import re
import time
from collections import Counter
from html import escape
from pathlib import Path
from uuid import uuid4

import nibabel as nb
import numpy as np
from nilearn import image as nlimage
from nilearn.plotting import plot_anat
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    Directory,
    File,
    InputMultiObject,
    SimpleInterface,
    Str,
    TraitedSpec,
    isdefined,
    traits,
)

try:
    from nireports._vendored.svgutils import transform as svgt
except ModuleNotFoundError:  # nireports versions before vendoring svgutils
    from svgutils import transform as svgt
from nireports.interfaces.reporting.base import SimpleBeforeAfterRPT
from nireports.reportlets.mosaic import plot_registration
from nireports.reportlets.utils import compose_view, cuts_from_bbox, extract_svg, robust_set_limits
from nireports.tools.ndimage import rotate_affine, rotation2canonical
from smriprep.interfaces.freesurfer import ReconAll

LOGGER = logging.getLogger('nipype.interface')

_ORI_TO_NAME = {
    'L': 'Left',
    'R': 'Right',
    'A': 'Anterior',
    'P': 'Posterior',
    'S': 'Superior',
    'I': 'Inferior',
}

_OPPOSITE = {
    'L': 'R',
    'R': 'L',
    'A': 'P',
    'P': 'A',
    'S': 'I',
    'I': 'S',
}


def _horizontal_label_edges(labels, x_edges, y_edges):
    """Merge adjacent pixel faces into straight segments to keep dense atlas SVGs small."""
    boundaries = np.diff(labels, axis=0, prepend=0, append=0) != 0
    transitions = np.diff(boundaries.astype('int8'), axis=1, prepend=0, append=0)
    rows, starts = np.nonzero(transitions == 1)
    _, stops = np.nonzero(transitions == -1)
    y = y_edges[rows]
    start_points = np.column_stack((x_edges[starts], y))
    end_points = np.column_stack((x_edges[stops], y))
    return np.stack((start_points, end_points), axis=1)


def _draw_atlas_boundaries(image):
    """Outline label transitions at the pixel edges of the displayed atlas slice."""
    from matplotlib import patheffects
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    labels = np.ma.filled(image.get_array(), 0)
    if not labels.any():
        return

    left, right, bottom, top = image.get_extent()
    first_y, last_y = (top, bottom) if image.origin == 'upper' else (bottom, top)
    x_edges = np.linspace(left, right, labels.shape[1] + 1)
    y_edges = np.linspace(first_y, last_y, labels.shape[0] + 1)
    horizontal = _horizontal_label_edges(labels, x_edges, y_edges)
    vertical = _horizontal_label_edges(labels.T, y_edges, x_edges)[..., ::-1]
    edges = np.concatenate((horizontal, vertical))
    path = Path(edges.reshape(-1, 2), np.tile([Path.MOVETO, Path.LINETO], len(edges)))
    outline = PathPatch(
        path,
        transform=image.get_transform(),
        fill=False,
        edgecolor='white',
        linewidth=0.4,
        capstyle='round',
        path_effects=[patheffects.withStroke(linewidth=0.95, foreground='#202020')],
    )
    image.axes.add_patch(outline)


def _plot_registration_with_overlays(
    anat_nii,
    div_id,
    plot_params=None,
    order=('z', 'x', 'y'),
    cuts=None,
    estimate_brightness=False,
    label=None,
    contour=None,
    compress='auto',
    dismiss_affine=False,
    overlays=None,
):
    """Local copy of NiReports plot_registration that handles the atlas mask overlay."""

    plot_params = {} if plot_params is None else dict(plot_params)
    if cuts is None:
        raise ValueError('Slice locations are required to plot the registration.')

    anat_nii = nb.Nifti1Image.from_image(anat_nii)

    overlay_images = []
    if overlays:
        overlay = overlays[0]
        params = dict(overlay.get('params', {}))
        overlay_img = nb.Nifti1Image.from_image(overlay['image'])
        overlay_images.append((overlay_img, params))

    if estimate_brightness:
        plot_params = robust_set_limits(np.asanyarray(anat_nii.dataobj).reshape(-1), plot_params)

    ribbon = False
    if contour is not None:
        contour = nb.Nifti1Image.from_image(contour)
        ribbon = np.array_equal(np.unique(contour.get_fdata()), [0, 2, 3, 41, 42])
        if ribbon:
            contour_data = contour.get_fdata() % 39
            white = nlimage.new_img_like(contour, contour_data == 2)
            pial = nlimage.new_img_like(contour, contour_data >= 2)

    if dismiss_affine:
        canonical_r = rotation2canonical(anat_nii)
        anat_nii = rotate_affine(anat_nii, rot=canonical_r)
        if contour is not None:
            contour = rotate_affine(contour, rot=canonical_r)
        if ribbon:
            white = rotate_affine(white, rot=canonical_r)
            pial = rotate_affine(pial, rot=canonical_r)
        rotated_overlays = []
        for overlay_img, params in overlay_images:
            rotated_overlays.append((rotate_affine(overlay_img, rot=canonical_r), params))
        overlay_images = rotated_overlays

    out_svgs = []
    for i, mode in enumerate(order):
        plot_params['display_mode'] = mode
        plot_params['cut_coords'] = cuts[mode]
        plot_params['title'] = label if i == 0 else None
        display = plot_anat(anat_nii, **plot_params)

        if ribbon:
            kwargs = {'levels': [0.5], 'linewidths': 0.5}
            display.add_contours(white, colors='b', **kwargs)
            display.add_contours(pial, colors='r', **kwargs)
        elif contour is not None:
            display.add_contours(contour, colors='r', levels=[0.5], linewidths=0.5)

        for overlay_img, params in overlay_images:
            image_counts = {view.ax: len(view.ax.images) for view in display.axes.values()}
            display.add_overlay(overlay_img, **params)
            for ax, previous in image_counts.items():
                if len(ax.images) > previous:
                    _draw_atlas_boundaries(ax.images[-1])

        svg = extract_svg(display, compress=compress)
        display.close()
        svg = svg.replace('figure_1', f'{div_id}-{mode}-{uuid4()}', 1)
        out_svgs.append(svgt.fromstring(svg))

    return out_svgs


def _blend_with_white(rgba, blend=0.5):
    """Return a muted variant of the RGBA color by mixing with white."""
    rgb = np.array(rgba[:3])
    muted_rgb = (1 - blend) * rgb + blend
    return (*muted_rgb.tolist(), rgba[3])


def get_world_pedir(orientation: str, pe_dir: str) -> str:
    """Return the world phase-encoding direction."""

    orientation = orientation.upper()
    axis = pe_dir[0].lower()
    idx = {'i': 0, 'j': 1, 'k': 2}[axis]
    letter = orientation[idx]

    if pe_dir.endswith('-'):
        start = letter
        end = _OPPOSITE[letter]
    else:
        start = _OPPOSITE[letter]
        end = letter

    return f'{_ORI_TO_NAME[start]}-{_ORI_TO_NAME[end]}'


SUBJECT_TEMPLATE = """\
\t<ul class="elem-desc">
\t\t<li>Subject ID: {subject_id}</li>
\t\t<li>Structural images: {n_t1s:d} T1-weighted {t2w}</li>
\t\t<li>PET series: {n_pet:d}</li>
{tasks}
\t\t<li>Standard output spaces: {std_spaces}</li>
\t\t<li>Non-standard output spaces: {nstd_spaces}</li>
\t\t<li>FreeSurfer reconstruction: {freesurfer_status}</li>
\t</ul>
"""

PET_TEMPLATE = """\
\t\t<details open>
\t\t<summary>{title}</summary>
\t\t<ul class="elem-desc">
\t\t\t<li>Original orientation: {ornt}</li>
\t\t\t<li>Registration: {registration}</li>
\t\t\t<li>Anatomical reference: {anat_reference}</li>
\t\t\t<li>Reference image: {reference}</li>
\t\t\t<li>Time zero: {time_zero}</li>
\t\t\t<li>Radiotracer: {radiotracer}</li>
\t\t\t<li>Injected dose: {dose}</li>
\t\t\t<li>Scan duration: {duration}</li>
\t\t\t<li>Number of frames: {n_frames}</li>
\t\t\t<li>Frame start times (seconds): {frame_start_times}</li>
\t\t\t<li>Frame durations (seconds): {frame_durations}</li>
\t\t</ul>
\t\t</details>
"""

ABOUT_TEMPLATE = """\t<ul>
\t\t<li>PETPrep version: {version}</li>
\t\t<li>PETPrep command: <code>{command}</code></li>
\t\t<li>Date preprocessed: {date}</li>
\t</ul>
</div>
"""


class SummaryOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='HTML segment containing summary')


class SummaryInterface(SimpleInterface):
    output_spec = SummaryOutputSpec

    def _run_interface(self, runtime):
        segment = self._generate_segment()
        fname = os.path.join(runtime.cwd, 'report.html')
        with open(fname, 'w') as fobj:
            fobj.write(segment)
        self._results['out_report'] = fname
        return runtime

    def _generate_segment(self):
        raise NotImplementedError


class SubjectSummaryInputSpec(BaseInterfaceInputSpec):
    t1w = InputMultiObject(File(exists=True), desc='T1w structural images')
    t2w = InputMultiObject(File(exists=True), desc='T2w structural images')
    subjects_dir = Directory(desc='FreeSurfer subjects directory')
    subject_id = Str(desc='Subject ID')
    pet = InputMultiObject(
        traits.Either(File(exists=True), traits.List(File(exists=True))),
        desc='PET series',
    )
    std_spaces = traits.List(Str, desc='list of standard spaces')
    nstd_spaces = traits.List(Str, desc='list of non-standard spaces')


class SubjectSummaryOutputSpec(SummaryOutputSpec):
    # This exists to ensure that the summary is run prior to the first ReconAll
    # call, allowing a determination whether there is a pre-existing directory
    subject_id = Str(desc='FreeSurfer subject ID')


class SubjectSummary(SummaryInterface):
    input_spec = SubjectSummaryInputSpec
    output_spec = SubjectSummaryOutputSpec

    def _run_interface(self, runtime):
        if isdefined(self.inputs.subject_id):
            self._results['subject_id'] = self.inputs.subject_id
        return super()._run_interface(runtime)

    def _generate_segment(self):
        BIDS_NAME = re.compile(
            r'^(.*\/)?'
            '(?P<subject_id>sub-[a-zA-Z0-9]+)'
            '(_(?P<session_id>ses-[a-zA-Z0-9]+))?'
            '(_(?P<task_id>task-[a-zA-Z0-9]+))?'
            '(_(?P<acq_id>acq-[a-zA-Z0-9]+))?'
            '(_(?P<rec_id>rec-[a-zA-Z0-9]+))?'
            '(_(?P<run_id>run-[a-zA-Z0-9]+))?'
        )

        if not isdefined(self.inputs.subjects_dir):
            freesurfer_status = 'Not run'
        else:
            recon = ReconAll(
                subjects_dir=self.inputs.subjects_dir,
                subject_id='sub-' + self.inputs.subject_id,
                T1_files=self.inputs.t1w,
                flags='-noskullstrip',
            )
            if recon.cmdline.startswith('echo'):
                freesurfer_status = 'Pre-existing directory'
            else:
                freesurfer_status = 'Run by PETPrep'

        t2w_seg = ''
        if self.inputs.t2w:
            t2w_seg = f'(+ {len(self.inputs.t2w):d} T2-weighted)'

        # Add list of tasks with number of runs
        pet_series = self.inputs.pet or []

        counts = Counter(
            (BIDS_NAME.search(series).groupdict().get('task_id') or 'task-<none>')[5:]
            for series in pet_series
        )

        tasks = ''
        if counts:
            header = '\t\t<ul class="elem-desc">'
            footer = '\t\t</ul>'
            lines = [
                f'\t\t\t<li>Task: {task_id} ({n_runs:d} run{"" if n_runs == 1 else "s"})</li>'
                for task_id, n_runs in sorted(counts.items())
            ]
            tasks = '\n'.join([header] + lines + [footer])

        return SUBJECT_TEMPLATE.format(
            subject_id=self.inputs.subject_id,
            n_t1s=len(self.inputs.t1w),
            t2w=t2w_seg,
            n_pet=len(pet_series),
            tasks=tasks,
            std_spaces=', '.join(self.inputs.std_spaces),
            nstd_spaces=', '.join(self.inputs.nstd_spaces),
            freesurfer_status=freesurfer_status,
        )


class PETSummaryInputSpec(TraitedSpec):
    registration = traits.Enum(
        'mri_coreg',
        'mri_robust_register',
        'ants_registration',
        'auto_select',
        'identity',
        'Precomputed',
        mandatory=True,
        desc='PET/anatomical registration method',
    )
    registration_winner = traits.Enum(
        None,
        'ants',
        'freesurfer',
        allow_none=True,
        desc='Winner selected during automatic PET-to-T1w registration',
    )
    registration_score = traits.Either(
        None,
        traits.Float(),
        usedefault=True,
        desc='Similarity metric from PET-to-T1w registration',
    )
    registration_dof = traits.Enum(
        6, 9, 12, desc='Registration degrees of freedom', mandatory=True
    )
    orientation = traits.Str(mandatory=True, desc='Orientation of the voxel axes')
    metadata = traits.Dict(desc='PET metadata dictionary')
    anatref_strategy = traits.Enum(
        't1w', 'nu', 'auto', desc='Anatomical reference used for registration'
    )
    requested_anatref = traits.Enum(
        None, 't1w', 'nu', 'auto', allow_none=True, desc='Requested anatomical reference'
    )
    volume_ratio = traits.Either(
        None,
        traits.Float(),
        usedefault=True,
        desc='PET-to-T1w mask volume ratio used for anatref auto-selection',
    )
    petref_strategy = traits.Enum(
        'template',
        'twa',
        'sum',
        'first5min',
        'auto',
        mandatory=True,
        desc='PET reference generation strategy',
    )
    requested_petref_strategy = traits.Enum(
        'template',
        'twa',
        'sum',
        'first5min',
        'auto',
        desc='User-requested PET reference strategy',
    )
    hmc_disabled = traits.Bool(False, desc='Head motion correction disabled')


class PETSummary(SummaryInterface):
    input_spec = PETSummaryInputSpec

    def _generate_segment(self):
        dof = self.inputs.registration_dof
        # TODO: Add a note about registration_init below?
        if self.inputs.registration == 'Precomputed':
            reg = 'Precomputed affine transformation'
        elif self.inputs.registration == 'mri_coreg':
            reg = f'FreeSurfer <code>mri_coreg</code> - {dof} dof'
        elif self.inputs.registration == 'ants_registration':
            reg = f'ANTs <code>ants_registration</code> ({dof} DoF)'
        elif self.inputs.registration == 'mri_robust_register':
            reg = 'FreeSurfer <code>mri_robust_register</code> (NMI cost)'
        elif self.inputs.registration == 'identity':
            reg = 'Header-defined identity transformation (no registration optimization)'
        elif self.inputs.registration == 'auto_select':
            winner = self.inputs.registration_winner
            if winner == 'ants':
                winner_desc = 'ANTs'
            elif winner == 'freesurfer':
                winner_desc = 'FreeSurfer'
            else:
                winner_desc = 'not recorded'
            score = getattr(self.inputs, 'registration_score', None)
            metric_desc = ''
            if score is not None and isdefined(score):
                metric_desc = f'; similarity metric: {score:g}'
            reg = (
                'Automatic selection between FreeSurfer and ANTs '
                f'(best score: {winner_desc}{metric_desc})'
            )
        else:
            reg = f'Unknown registration method: {self.inputs.registration}'

        anat_map = {
            't1w': 'Preprocessed T1w image',
            'nu': 'FreeSurfer bias-corrected volume (nu.mgz)',
            'auto': 'Automatically selected anatomical reference',
        }
        anat_reference = anat_map.get(self.inputs.anatref_strategy, 'Unknown')
        requested_anat = getattr(self.inputs, 'requested_anatref', None)
        volume_ratio = getattr(self.inputs, 'volume_ratio', None)
        if requested_anat == 'auto' and volume_ratio is not None:
            anat_reference += f' (PET/T1w mask volume ratio: {volume_ratio:.2f})'
        if requested_anat and requested_anat != self.inputs.anatref_strategy:
            anat_reference += f" (requested '{requested_anat}')"

        reference_map = {
            'template': 'Motion correction template',
            'twa': 'Time-weighted average of motion-corrected series',
            'sum': 'Summed motion-corrected series',
            'first5min': 'Early (0-5 minute) average of motion-corrected series',
            'auto': 'Automatically selected reference',
        }
        petref_strategy = reference_map.get(self.inputs.petref_strategy, 'Unknown')
        requested = getattr(self.inputs, 'requested_petref_strategy', None)
        if requested and requested != self.inputs.petref_strategy:
            petref_strategy += f" (requested '{requested}')"
        if self.inputs.hmc_disabled:
            petref_strategy += ' (head motion correction disabled)'

        return PET_TEMPLATE.format(
            title='Summary',
            registration=reg,
            anat_reference=anat_reference,
            reference=petref_strategy,
            ornt=self.inputs.orientation,
            **_pet_acquisition_metadata(self.inputs.metadata),
        )


# Backward compatibility alias
FunctionalSummaryInputSpec = PETSummaryInputSpec
FunctionalSummary = PETSummary


def _pet_acquisition_metadata(metadata, *, n_frames=None):
    """Format the BIDS acquisition fields shared by both PET reports."""
    meta = metadata or {}
    starts = meta.get('FrameTimesStart')
    durations = meta.get('FrameDuration')
    duration = None
    if isinstance(starts, list) and starts:
        n_frames = len(starts)
        if isinstance(durations, list) and durations:
            duration = starts[-1] + durations[-1]
        elif isinstance(durations, (int, float)):
            duration = starts[-1] + durations
    elif isinstance(durations, list) and durations:
        n_frames = len(durations)
        duration = sum(durations)
    elif isinstance(durations, (int, float)):
        duration = durations

    tracer = meta.get('TracerName')
    radionuclide = meta.get('TracerRadionuclide')
    dose = meta.get('InjectedRadioactivity')
    dose_units = meta.get('InjectedRadioactivityUnits')
    fields = {
        'radiotracer': f'{radionuclide}{tracer}' if tracer and radionuclide else None,
        'dose': f'{dose} {dose_units}' if dose is not None and dose_units else dose,
        'time_zero': meta.get('TimeZero'),
        'duration': f'{duration / 60:.1f} minutes' if duration is not None else None,
        'n_frames': n_frames,
        'frame_start_times': starts,
        'frame_durations': durations,
    }
    return {
        key: escape(str(value)) if value is not None else 'n/a' for key, value in fields.items()
    }


class PETOnlySummaryInputSpec(TraitedSpec):
    source_file = File(exists=True, mandatory=True, desc='Original PET acquisition')
    metadata = traits.Dict(desc='PET metadata dictionary')
    template_spaces = traits.List(Str, mandatory=True, desc='TemplateFlow reference spaces')
    petref_strategy = Str(mandatory=True, desc='Selected PET reference strategy')


class PETOnlySummary(SummaryInterface):
    """Describe one PET acquisition and its template-space preprocessing."""

    input_spec = PETOnlySummaryInputSpec

    def _generate_segment(self):
        image = nb.load(self.inputs.source_file)
        spaces = ', '.join(escape(space) for space in self.inputs.template_spaces)
        return PET_TEMPLATE.format(
            title=escape(Path(self.inputs.source_file).name),
            ornt=''.join(nb.aff2axcodes(image.affine)),
            registration='Direct PET-to-template normalization with ANTs',
            anat_reference=f'TemplateFlow T1w ({spaces})',
            reference=f'<code>desc-{escape(self.inputs.petref_strategy)}_petref</code>',
            **_pet_acquisition_metadata(
                self.inputs.metadata, n_frames=image.shape[3] if image.ndim == 4 else 1
            ),
        )


class AboutSummaryInputSpec(BaseInterfaceInputSpec):
    version = Str(desc='PETPREP version')
    command = Str(desc='PETPREP command')
    # Date not included - update timestamp only if version or command changes


class AboutSummary(SummaryInterface):
    input_spec = AboutSummaryInputSpec

    def _generate_segment(self):
        return ABOUT_TEMPLATE.format(
            version=self.inputs.version,
            command=self.inputs.command,
            date=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        )


def _occupied_slice_cuts(image):
    """Select distinct world-coordinate slices through labels in an axis-aligned RAS image."""
    mask = np.asanyarray(image.dataobj) != 0
    cuts = {}
    for axis, direction in enumerate('xyz'):
        other_axes = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(mask.any(axis=other_axes))
        if occupied.size == 0:
            occupied = np.arange(mask.shape[axis])
        ranks = np.linspace(0, len(occupied) - 1, min(7, len(occupied))).round().astype(int)
        origin, spacing = image.affine[axis, 3], image.affine[axis, axis]
        cuts[direction] = (origin + spacing * occupied[ranks]).tolist()
    return cuts


class PETReferenceMaskReport(SimpleBeforeAfterRPT):
    """Compare normalized PET and the template on slices through the final reference mask."""

    def _generate_report(self):
        contour = nlimage.reorder_img(self.inputs.wm_seg, resample='nearest')
        empty = not np.any(contour.dataobj)
        cuts = _occupied_slice_cuts(contour)

        panels = []
        for background, path, label in (
            ('template', self.inputs.after, self.inputs.after_label),
            ('pet', self.inputs.before, self.inputs.before_label),
        ):
            panels.append(
                plot_registration(
                    nb.load(path),
                    background,
                    cuts=cuts,
                    estimate_brightness=True,
                    label=f'{label} (empty mask)' if empty else label,
                    contour=None if empty else contour,
                    compress=self.inputs.compress_report,
                )
            )
        compose_view(*panels, out_file=self._out_report)


class _AtlasROIsReportInputSpec(BaseInterfaceInputSpec):
    t1w_image = File(exists=True, mandatory=True, desc='Anatomical or template T1w image')
    petref_image = File(exists=True, mandatory=True, desc='PET reference image')
    segmentation = File(exists=True, mandatory=True, desc='Atlas segmentation in PET space')
    dseg_tsv = File(exists=True, mandatory=True, desc='Atlas label lookup table')
    atlas_name = Str(desc='Atlas name used for labeling')
    template_space = Str(desc='Shared template space of the normalized PET and atlas')


class _AtlasROIsReportOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='SVG plot showing atlas regions')


class AtlasROIsReport(SimpleInterface):
    """Generate a figure showing atlas regions overlaid on T1w and PET images."""

    input_spec = _AtlasROIsReportInputSpec
    output_spec = _AtlasROIsReportOutputSpec

    def _run_interface(self, runtime):
        import matplotlib
        import pandas as pd

        matplotlib.use('Agg', force=True)
        from matplotlib import cm
        from matplotlib import pyplot as plt
        from matplotlib.colors import ListedColormap, is_color_like, to_rgba
        from matplotlib.patches import Patch

        atlas_labels = pd.read_csv(self.inputs.dseg_tsv, sep='\t')
        label_ids = atlas_labels.get('index', atlas_labels.iloc[:, 0]).astype(int)
        if 'name' in atlas_labels:
            label_names = atlas_labels['name']
        else:
            label_names = atlas_labels.iloc[:, 1] if len(atlas_labels.columns) > 1 else label_ids
        label_lookup = dict(zip(label_ids, map(str, label_names), strict=False))
        template_view = isdefined(self.inputs.template_space)
        supplied_colors = (
            dict(zip(label_ids, atlas_labels['color'], strict=True))
            if template_view and 'color' in atlas_labels
            else {}
        )

        t1w_img = nb.load(self.inputs.t1w_image)
        pet_img = nb.load(self.inputs.petref_image)
        seg_img = nb.load(self.inputs.segmentation)

        seg_data = np.asanyarray(seg_img.dataobj)
        if np.issubdtype(seg_data.dtype, np.floating):
            seg_data = np.rint(seg_data)
        unique_labels, inverse = np.unique(seg_data, return_inverse=True)
        present_labels = [int(i) for i in unique_labels if i != 0 and i in label_lookup]
        color_indices = {label: i for i, label in enumerate(present_labels, start=1)}
        lookup = np.array([color_indices.get(i, 0) for i in unique_labels], dtype='int32')
        overlay_data = lookup[inverse].reshape(seg_img.shape)
        overlay_img = nb.Nifti1Image(overlay_data, seg_img.affine, seg_img.header)

        muting_cycle = 2
        n_base_colors = max(1, int(np.ceil(len(present_labels) / muting_cycle)))
        if hasattr(matplotlib, 'colormaps'):
            color_map = matplotlib.colormaps.get_cmap('gist_rainbow').resampled(n_base_colors)
        else:
            color_map = cm.get_cmap('gist_rainbow', n_base_colors)
        rgba_colors = [(0, 0, 0, 0)]
        legend_handles = []
        for idx, label in enumerate(present_labels):
            base_idx = min(n_base_colors - 1, idx // muting_cycle)
            rgba = color_map(base_idx)
            if idx % muting_cycle:
                rgba = _blend_with_white(rgba)
            supplied = supplied_colors.get(label)
            if isinstance(supplied, str) and is_color_like(supplied):
                rgba = to_rgba(supplied)
            rgba_colors.append((*rgba[:3], 0.72))
            legend_handles.append(
                Patch(
                    facecolor=rgba[:3],
                    edgecolor='none',
                    label=f'{label} - {label_lookup[label]}',
                )
            )
        cmap = ListedColormap(rgba_colors)

        t1_label, pet_label = 'T1w', 'PET'
        if template_view:
            # Both backgrounds and the final PET-grid atlas share template world coordinates,
            # even when their voxel grids differ (e.g., res-native).
            overlay_img = nlimage.reorder_img(overlay_img, resample='nearest', copy_header=True)
            cuts = _occupied_slice_cuts(overlay_img)
            atlas = self.inputs.atlas_name if isdefined(self.inputs.atlas_name) else 'Atlas'
            if not present_labels:
                atlas += ' (no atlas labels on PET grid)'
            t1_label = f'{atlas} on {self.inputs.template_space} T1w'
            pet_label = f'{atlas} on Normalized PET'
        else:
            mask_img = (
                nlimage.new_img_like(seg_img, (overlay_data > 0).astype(np.uint8))
                if present_labels
                else nlimage.threshold_img(t1w_img, 1e-3)
            )
            cuts = cuts_from_bbox(mask_img, cuts=7)

        overlay_params = {
            'image': overlay_img,
            'params': {
                'cmap': cmap,
                'vmin': 0,
                'vmax': len(rgba_colors) - 1,
                'resampling_interpolation': 'nearest',
                'interpolation': 'nearest',
            },
        }

        t1_svgs = _plot_registration_with_overlays(
            t1w_img,
            'atlas-t1',
            cuts=cuts,
            estimate_brightness=True,
            label=t1_label,
            dismiss_affine=not template_view,
            overlays=[overlay_params] if present_labels else [],
        )

        pet_svgs = _plot_registration_with_overlays(
            pet_img,
            'atlas-pet',
            cuts=cuts,
            estimate_brightness=True,
            label=pet_label,
            dismiss_affine=not template_view,
            overlays=[overlay_params] if present_labels else [],
        )

        legend_svg = None
        if legend_handles:
            legend_cols = min(5, len(legend_handles))
            rows = int(np.ceil(len(legend_handles) / legend_cols))
            fig, ax = plt.subplots(figsize=(12, max(1.0, rows * 0.4)))
            ax.axis('off')
            ax.legend(
                handles=legend_handles,
                ncol=legend_cols,
                loc='center',
                frameon=False,
                fontsize=10,
            )
            buf = io.StringIO()
            fig.savefig(buf, format='svg', bbox_inches='tight')
            plt.close(fig)
            buf.seek(0)
            legend_svg = svgt.fromstring(buf.getvalue())

        out_file = os.path.join(runtime.cwd, 'atlas_rois.svg')
        background, foreground = (t1_svgs, pet_svgs) if template_view else (pet_svgs, t1_svgs)
        compose_view(background, foreground, out_file=out_file)
        if legend_svg:
            overlay_svg = svgt.fromfile(out_file)
            _, _, width, height = map(float, overlay_svg.root.get('viewBox').split())
            _, _, leg_width, leg_height = map(float, legend_svg.root.get('viewBox').split())
            scale = width / leg_width
            legend = legend_svg.getroot()
            legend.moveto(0, height, scale_x=scale)
            overlay_svg.append(legend)
            overlay_svg.root.set('viewBox', f'0 0 {width} {height + leg_height * scale}')
            overlay_svg.save(out_file)

        self._results['out_file'] = out_file
        return runtime
