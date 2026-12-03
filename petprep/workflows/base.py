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
"""
PETPrep base processing workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_petprep_wf
.. autofunction:: init_single_subject_wf

"""

import os
import sys
import warnings
from copy import deepcopy
from math import prod

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from packaging.version import Version

from .. import config
from ..interfaces import DerivativesDataSink
from ..interfaces.reports import AboutSummary, SubjectSummary


def _build_segmentation_boilerplate(seg: str) -> str:
    """Compose segmentation boilerplate text for the selected workflow."""
    from ..utils.atlas import load_atlas_config

    atlas_config = load_atlas_config()
    atlas_citations = {
        'MASSP20': ' [@massp20].',
        'HOCPA': ' [@hocpa].',
        'Buckner20117Networks': ' [@buckner2011].',
        'Buckner201117Networks': ' [@buckner2011].',
        'Diedrichsen2009': ' [@diedrichsen2009; @diedrichsen2011].',
    }

    if seg in atlas_config:
        citation = atlas_citations.get(
            seg, ' [@schaefer2018].' if seg.startswith('Schaefer2018') else '.'
        )
        return (
            f'A brain mask was computed and the structural image was segmented with the '
            f'``{seg}`` atlas, which was warped into anatomical space{citation}'
        )

    return (
        f'A brain mask was computed and the structural image was segmented using the '
        f'``{seg}`` FreeSurfer workflow [@fs_reconall].'
    )


def _build_pvc_boilerplate(pvc_tool: str, pvc_method: str, pvc_psf: tuple[float, ...]) -> str:
    """Compose PVC boilerplate text including tool references."""
    pvc_citation = {'petpvc': '[@petpvc]', 'petsurfer': '[@petsurfer]'}.get(pvc_tool.lower())
    citation_text = f' {pvc_citation}' if pvc_citation else ''
    return (
        f' Partial volume correction was applied using ``{pvc_tool}`` '
        f'with method ``{pvc_method}`` and PSF {pvc_psf} mm{citation_text}.'
    )


def _build_reference_mask_boilerplate(
    ref_mask_name: str, ref_mask_index: tuple[int, ...] | None, *, extract_tac: bool = True
) -> str:
    """Compose reference-mask boilerplate text."""
    if ref_mask_index:
        description = (
            f' A reference region mask for ``{ref_mask_name}`` was generated using '
            f'segmentation labels {ref_mask_index}.'
        )
    elif ref_mask_name == 'inferiorcerebellum':
        description = (
            ' An inferior cerebellar gray matter reference mask was generated in anatomical '
            'space using the atlas partitions described by Baker et al. [@baker2017inferior]. '
            'The inferior and superior Diedrichsen masks were smoothed at 8 mm FWHM. '
            'FreeSurfer cerebellar cortex voxels with greater inferior than superior weight '
            'formed the reference region.'
        )
    elif ref_mask_name == 'semiovale':
        description = (
            ' A predefined reference region mask for ``semiovale`` was generated in '
            'centrum semiovale white matter following the optimized reference-region strategy '
            'for [11C]UCB-J described by Khattar et al. [@doi:10.1177/0271678X261441071].'
        )
    else:
        description = f' A predefined reference region mask for ``{ref_mask_name}`` was generated.'

    if extract_tac:
        description += ' The corresponding time-activity curve was extracted.'
    return description


def init_petprep_wf():
    """
    Build *PETPrep*'s pipeline.

    This workflow organizes the execution of PETPREP, with a sub-workflow for
    each subject.

    If FreeSurfer's ``recon-all`` is to be run, a corresponding folder is created
    and populated with any needed template subjects under the derivatives folder.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from petrep.workflows.tests import mock_config
            from petprep.workflows.base import init_petprep_wf
            with mock_config():
                wf = init_petprep_wf()

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSFreeSurferDir

    from ..utils.bids import get_subject_modality_status

    ver = Version(config.environment.version)

    petprep_wf = Workflow(name=f'petprep_{ver.major}_{ver.minor}_wf')
    petprep_wf.base_dir = config.execution.work_dir

    freesurfer = config.workflow.run_reconall and not config.workflow.pet_only
    if freesurfer:
        fsdir = pe.Node(
            BIDSFreeSurferDir(
                derivatives=config.execution.output_dir,
                freesurfer_home=os.getenv('FREESURFER_HOME'),
                spaces=config.workflow.spaces.get_fs_spaces(),
                minimum_fs_version='7.0.0',
            ),
            name=f'fsdir_run_{config.execution.run_uuid.replace("-", "_")}',
            run_without_submitting=True,
        )
        if config.execution.fs_subjects_dir is not None:
            fsdir.inputs.subjects_dir = str(config.execution.fs_subjects_dir.absolute())

    processing_groups = config.execution.processing_groups or [
        (subject_id, None) for subject_id in config.execution.participant_label
    ]

    valid_groups = []
    for subject_id, session_id in processing_groups:
        bids_filters = _session_bids_filters(session_id)
        status = get_subject_modality_status(
            bids_dir=config.execution.bids_dir,
            subject_id=subject_id,
            bids_filters=bids_filters,
            derivatives=config.execution.derivatives,
            anat_only=config.workflow.anat_only,
        )
        missing = [
            modality
            for modality, present in (('PET', status['pet']), ('T1w', status['t1w']))
            if not present and not (modality == 'T1w' and config.workflow.pet_only)
        ]
        if missing:
            config.loggers.workflow.warning(
                f'Skipping {_fmt_group(subject_id, session_id)}: '
                f'missing required {" and ".join(missing)} data.'
            )
            continue
        valid_groups.append((subject_id, session_id))

    if not valid_groups:
        raise RuntimeError(
            'No subjects with the required PET and T1w inputs remain after subject-level checks.'
        )

    sessionwise = config.workflow.subject_anatomical_reference == 'sessionwise'
    for subject_id, session_id in valid_groups:
        single_subject_wf = init_single_subject_wf(
            subject_id,
            session_id=session_id if sessionwise else None,
        )

        log_dir = config.execution.petprep_dir / f'sub-{subject_id}'
        if sessionwise and session_id is not None:
            log_dir /= f'ses-{_stringify_sessions(session_id)}'
        log_dir = log_dir / 'log' / config.execution.run_uuid

        single_subject_wf.config['execution']['crashdump_dir'] = str(log_dir)
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)
        if freesurfer:
            petprep_wf.connect(fsdir, 'subjects_dir', single_subject_wf, 'inputnode.subjects_dir')
        else:
            petprep_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'petprep.toml')

    return petprep_wf


def init_single_subject_wf(subject_id: str, session_id: str | list[str] | None = None):
    """
    Organize the preprocessing pipeline for a single subject.

    It collects and reports information about the subject, and prepares
    sub-workflows to perform anatomical and PET preprocessing.
    Anatomical preprocessing is performed in a single workflow, regardless of
    the number of sessions.
    Functional preprocessing is performed using a separate workflow for each
    individual PET series.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from petprep.workflows.tests import mock_config
            from petprep.workflows.base import init_single_subject_wf
            with mock_config():
                wf = init_single_subject_wf('01')

    Parameters
    ----------
    subject_id : :obj:`str`
        Subject label for this single-subject workflow.

    Inputs
    ------
    subjects_dir : :obj:`str`
        FreeSurfer's ``$SUBJECTS_DIR``.

    """
    if config.workflow.pet_only:
        from .pet.pet_only import init_pet_only_subject_wf

        return init_pet_only_subject_wf(subject_id=subject_id, session_id=session_id)

    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSDataGrabber, BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION
    from niworkflows.interfaces.utility import KeySelect
    from niworkflows.utils.spaces import Reference
    from smriprep.workflows.anatomical import init_anat_fit_wf
    from smriprep.workflows.outputs import (
        init_ds_anat_volumes_wf,
        init_ds_grayord_metrics_wf,
        init_ds_surfaces_wf,
        init_template_iterator_wf,
    )
    from smriprep.workflows.surfaces import (
        init_gifti_morphometrics_wf,
        init_hcp_morphometrics_wf,
        init_morph_grayords_wf,
        init_resample_surfaces_wf,
        init_segs_to_native_wf,
    )

    from petprep.interfaces.segmentation import ensure_mcr2019b_available
    from petprep.utils.bids import collect_subject_data
    from petprep.workflows.pet.base import init_pet_wf
    from petprep.workflows.pet.reference_mask import needs_aparcaseg
    from petprep.workflows.pet.segmentation import init_segmentation_wf

    ses_str = _stringify_sessions(session_id)
    workflow = Workflow(
        name='_'.join(['sub', subject_id, *(('ses', ses_str) if ses_str else ()), 'wf'])
    )
    workflow.__desc__ = f"""
Results included in this manuscript come from preprocessing
performed using *PETPrep* {config.environment.version}
(@fmriprep1; @fmriprep2; RRID:SCR_016216),
which is based on *Nipype* {config.environment.nipype_version}
(@nipype1; @nipype2; RRID:SCR_002502).

"""
    workflow.__postdesc__ = f"""

Many internal operations of *PETPrep* use
*Nilearn* {NILEARN_VERSION} [@nilearn, RRID:SCR_001362],
mostly within the PET processing workflow.
For more details of the pipeline, see [the section corresponding
to workflows in *PETPrep*'s documentation]\
(https://petprep.readthedocs.io/en/latest/workflows.html \
"PETPrep's documentation").


### Copyright Waiver

The above boilerplate text was automatically generated by PETPrep
with the express intention that users should copy and paste this
text into their manuscripts *unchanged*.
It is released under the [CC0]\
(https://creativecommons.org/publicdomain/zero/1.0/) license.

### References

"""
    subject_data = collect_subject_data(
        config.execution.bids_dir,
        subject_id,
        session_id=session_id
        if config.workflow.subject_anatomical_reference == 'sessionwise'
        else None,
        bids_filters=_session_bids_filters(session_id),
    )

    if 'flair' in config.workflow.ignore:
        subject_data['flair'] = []
    if 't2w' in config.workflow.ignore:
        subject_data['t2w'] = []

    anat_only = config.workflow.anat_only
    # Make sure we always go through these two checks
    if not anat_only and not subject_data['pet']:
        raise RuntimeError(
            f'No PET images found for {_fmt_group(subject_id, session_id)}. '
            'All workflows require PET images.'
        )

    pet_runs = subject_data['pet']

    _warn_about_submillimeter_recon(
        subject_id=subject_id,
        session_id=session_id,
        t1w_files=subject_data['t1w'],
        pet_runs=pet_runs,
    )

    if subject_data['roi']:
        warnings.warn(
            f'Lesion mask {subject_data["roi"]} found. '
            'Future versions of PETPrep will use alternative conventions. '
            'Please refer to the documentation before upgrading.',
            FutureWarning,
            stacklevel=1,
        )

    spaces = config.workflow.spaces
    msm_sulc = config.workflow.run_msmsulc

    anatomical_cache = {}
    if config.execution.derivatives:
        from smriprep.utils.bids import collect_derivatives as collect_anat_derivatives

        std_spaces = spaces.get_spaces(nonstandard=False, dim=(3,))
        std_spaces.append('fsnative')
        for deriv_dir in config.execution.derivatives.values():
            anatomical_cache.update(
                collect_anat_derivatives(
                    derivatives_dir=deriv_dir,
                    subject_id=subject_id,
                    std_spaces=std_spaces,
                    session_id=session_id,
                )
            )

    inputnode = pe.Node(niu.IdentityInterface(fields=['subjects_dir']), name='inputnode')

    bidssrc = pe.Node(
        BIDSDataGrabber(
            subject_data=subject_data,
            anat_only=config.workflow.anat_only,
            require_bold=False,
            require_pet=bool(subject_data['pet']),
            subject_id=subject_id,
            anat_derivatives=anatomical_cache if anatomical_cache else None,
        ),
        name='bidssrc',
    )

    bids_info = pe.Node(
        BIDSInfo(bids_dir=config.execution.bids_dir, bids_validate=False), name='bids_info'
    )

    summary = pe.Node(
        SubjectSummary(
            std_spaces=spaces.get_spaces(nonstandard=False),
            nstd_spaces=spaces.get_spaces(standard=False),
        ),
        name='summary',
        run_without_submitting=True,
    )

    about = pe.Node(
        AboutSummary(version=config.environment.version, command=' '.join(sys.argv)),
        name='about',
        run_without_submitting=True,
    )

    ds_report_summary = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.petprep_dir, desc='summary', datatype='figures'
        ),
        name='ds_report_summary',
        run_without_submitting=True,
    )

    ds_report_about = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.petprep_dir, desc='about', datatype='figures'
        ),
        name='ds_report_about',
        run_without_submitting=True,
    )

    bids_root = str(config.execution.bids_dir)
    petprep_dir = str(config.execution.petprep_dir)
    omp_nthreads = config.nipype.omp_nthreads

    # Build the workflow
    anat_fit_wf = init_anat_fit_wf(
        bids_root=bids_root,
        output_dir=petprep_dir,
        freesurfer=config.workflow.run_reconall,
        hires=config.workflow.hires,
        fs_no_resume=config.workflow.fs_no_resume,
        longitudinal=config.workflow.subject_anatomical_reference == 'unbiased',
        msm_sulc=msm_sulc,
        t1w=subject_data['t1w'],
        t2w=subject_data['t2w'],
        flair=subject_data['flair'],
        skull_strip_mode=config.workflow.skull_strip_t1w,
        skull_strip_template=Reference.from_string(config.workflow.skull_strip_template)[0],
        spaces=spaces,
        precomputed=anatomical_cache,
        omp_nthreads=omp_nthreads,
        sloppy=config.execution.sloppy,
        skull_strip_fixed_seed=config.workflow.skull_strip_fixed_seed,
    )

    # allow to run with anat-fast-track on PET-only dataset
    if 't1w_preproc' in anatomical_cache and not subject_data['t1w']:
        config.loggers.workflow.debug(
            f'No T1w image found; using precomputed T1w image: {anatomical_cache["t1w_preproc"]}'
        )
        workflow.connect([
            (bidssrc, bids_info, [(('pet', _fix_multi_source_name, session_id), 'in_file')]),
            (anat_fit_wf, summary, [('outputnode.t1w_preproc', 't1w')]),
            (anat_fit_wf, ds_report_summary, [('outputnode.t1w_preproc', 'source_file')]),
            (anat_fit_wf, ds_report_about, [('outputnode.t1w_preproc', 'source_file')]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (bidssrc, bids_info, [(('t1w', _fix_multi_source_name, session_id), 'in_file')]),
            (bidssrc, summary, [('t1w', 't1w')]),
            (bidssrc, ds_report_summary, [(('t1w', _fix_multi_source_name, session_id), 'source_file')]),
            (bidssrc, ds_report_about, [(('t1w', _fix_multi_source_name, session_id), 'source_file')]),
        ])  # fmt:skip

    workflow.connect([
        (inputnode, anat_fit_wf, [('subjects_dir', 'inputnode.subjects_dir')]),
        (bidssrc, anat_fit_wf, [
            ('t1w', 'inputnode.t1w'),
            ('t2w', 'inputnode.t2w'),
            ('roi', 'inputnode.roi'),
            ('flair', 'inputnode.flair'),
        ]),
        (
            bids_info,
            anat_fit_wf,
            [(('subject', _subject_fs_id, session_id), 'inputnode.subject_id')],
        ),
        # Reporting connections
        (inputnode, summary, [('subjects_dir', 'subjects_dir')]),
        (bidssrc, summary, [('t2w', 't2w'), ('pet', 'pet')]),
        (bids_info, summary, [('subject', 'subject_id')]),
        (summary, ds_report_summary, [('out_report', 'in_file')]),
        (about, ds_report_about, [('out_report', 'in_file')]),
    ])  # fmt:skip

    # Set up the template iterator once, if used
    template_iterator_wf = None
    select_MNI2009c_xfm = None
    if config.workflow.level == 'full':
        if spaces.cached.get_spaces(nonstandard=False, dim=(3,)):
            template_iterator_wf = init_template_iterator_wf(
                spaces=spaces, sloppy=config.execution.sloppy
            )
            ds_std_volumes_wf = init_ds_anat_volumes_wf(
                bids_root=bids_root,
                output_dir=petprep_dir,
                name='ds_std_volumes_wf',
            )
            workflow.connect([
                (anat_fit_wf, template_iterator_wf, [
                    ('outputnode.template', 'inputnode.template'),
                    ('outputnode.anat2std_xfm', 'inputnode.anat2std_xfm'),
                ]),
                (anat_fit_wf, ds_std_volumes_wf, [
                    ('outputnode.t1w_valid_list', 'inputnode.source_files'),
                    ('outputnode.t1w_preproc', 'inputnode.anat_preproc'),
                    ('outputnode.t1w_mask', 'inputnode.anat_mask'),
                    ('outputnode.t1w_dseg', 'inputnode.anat_dseg'),
                    ('outputnode.t1w_tpms', 'inputnode.anat_tpms'),
                ]),
                (template_iterator_wf, ds_std_volumes_wf, [
                    ('outputnode.std_t1w', 'inputnode.ref_file'),
                    ('outputnode.anat2std_xfm', 'inputnode.anat2std_xfm'),
                    ('outputnode.space', 'inputnode.space'),
                    ('outputnode.resolution', 'inputnode.resolution'),
                ]),
            ])  # fmt:skip

        if 'MNI152NLin2009cAsym' in spaces.get_spaces():
            select_MNI2009c_xfm = pe.Node(
                KeySelect(fields=['std2anat_xfm'], key='MNI152NLin2009cAsym'),
                name='select_MNI2009c_xfm',
                run_without_submitting=True,
            )
            workflow.connect([
                (anat_fit_wf, select_MNI2009c_xfm, [
                    ('outputnode.std2anat_xfm', 'std2anat_xfm'),
                    ('outputnode.template', 'keys'),
                ]),
            ])  # fmt:skip

        # Thread MNI152NLin6Asym standard outputs to CIFTI subworkflow, skipping
        # the iterator, which targets only output spaces.
        # This can lead to duplication in the working directory if people actually
        # want MNI152NLin6Asym outputs, but we'll live with it.
        if config.workflow.cifti_output:
            from smriprep.interfaces.templateflow import TemplateFlowSelect

            ref = Reference(
                'MNI152NLin6Asym',
                {'res': 2 if config.workflow.cifti_output == '91k' else 1},
            )

            select_MNI6_xfm = pe.Node(
                KeySelect(fields=['anat2std_xfm'], key=ref.fullname),
                name='select_MNI6',
                run_without_submitting=True,
            )
            select_MNI6_tpl = pe.Node(
                TemplateFlowSelect(template=ref.fullname, resolution=ref.spec['res']),
                name='select_MNI6_tpl',
            )
            workflow.connect([
                (anat_fit_wf, select_MNI6_xfm, [
                    ('outputnode.anat2std_xfm', 'anat2std_xfm'),
                    ('outputnode.template', 'keys'),
                ]),
            ])  # fmt:skip

            # Create CIFTI morphometrics
            curv_wf = init_gifti_morphometrics_wf(morphometrics=['curv'], name='curv_wf')
            hcp_morphometrics_wf = init_hcp_morphometrics_wf(omp_nthreads=omp_nthreads)
            morph_grayords_wf = init_morph_grayords_wf(
                grayord_density=config.workflow.cifti_output,
                omp_nthreads=omp_nthreads,
            )
            resample_surfaces_wf = init_resample_surfaces_wf(
                surfaces=['white', 'pial', 'midthickness'],
                grayord_density=config.workflow.cifti_output,
            )
            ds_grayord_metrics_wf = init_ds_grayord_metrics_wf(
                bids_root=bids_root,
                output_dir=petprep_dir,
                metrics=['curv', 'thickness', 'sulc'],
                cifti_output=config.workflow.cifti_output,
            )
            ds_fsLR_surfaces_wf = init_ds_surfaces_wf(
                output_dir=petprep_dir,
                surfaces=['white', 'pial', 'midthickness'],
                entities={
                    'space': 'fsLR',
                    'density': '32k' if config.workflow.cifti_output == '91k' else '59k',
                },
                name='ds_fsLR_surfaces_wf',
            )

            workflow.connect([
                (anat_fit_wf, curv_wf, [
                    ('outputnode.subject_id', 'inputnode.subject_id'),
                    ('outputnode.subjects_dir', 'inputnode.subjects_dir'),
                ]),
                (anat_fit_wf, hcp_morphometrics_wf, [
                    ('outputnode.subject_id', 'inputnode.subject_id'),
                    ('outputnode.thickness', 'inputnode.thickness'),
                    ('outputnode.sulc', 'inputnode.sulc'),
                    ('outputnode.midthickness', 'inputnode.midthickness'),
                ]),
                (curv_wf, hcp_morphometrics_wf, [
                    ('outputnode.curv', 'inputnode.curv'),
                ]),
                (anat_fit_wf, resample_surfaces_wf, [
                    ('outputnode.white', 'inputnode.white'),
                    ('outputnode.pial', 'inputnode.pial'),
                    ('outputnode.midthickness', 'inputnode.midthickness'),
                    (
                        f"outputnode.sphere_reg_{'msm' if msm_sulc else 'fsLR'}",
                        'inputnode.sphere_reg_fsLR',
                    ),
                ]),
                (anat_fit_wf, morph_grayords_wf, [
                    ('outputnode.midthickness', 'inputnode.midthickness'),
                    (
                        f'outputnode.sphere_reg_{"msm" if msm_sulc else "fsLR"}',
                        'inputnode.sphere_reg_fsLR',
                    ),
                    ('outputnode.cortex_mask', 'inputnode.roi'),
                ]),
                (hcp_morphometrics_wf, morph_grayords_wf, [
                    ('outputnode.curv', 'inputnode.curv'),
                    ('outputnode.thickness', 'inputnode.thickness'),
                    ('outputnode.sulc', 'inputnode.sulc'),
                ]),
                (resample_surfaces_wf, morph_grayords_wf, [
                    ('outputnode.midthickness_fsLR', 'inputnode.midthickness_fsLR'),
                ]),
                (anat_fit_wf, ds_grayord_metrics_wf, [
                    ('outputnode.t1w_valid_list', 'inputnode.source_files'),
                ]),
                (anat_fit_wf, ds_fsLR_surfaces_wf, [
                    ('outputnode.t1w_valid_list', 'inputnode.source_files'),
                ]),
                (morph_grayords_wf, ds_grayord_metrics_wf, [
                    ('outputnode.curv_fsLR', 'inputnode.curv'),
                    ('outputnode.curv_metadata', 'inputnode.curv_metadata'),
                    ('outputnode.thickness_fsLR', 'inputnode.thickness'),
                    ('outputnode.thickness_metadata', 'inputnode.thickness_metadata'),
                    ('outputnode.sulc_fsLR', 'inputnode.sulc'),
                    ('outputnode.sulc_metadata', 'inputnode.sulc_metadata'),
                ]),
                (resample_surfaces_wf, ds_fsLR_surfaces_wf, [
                    ('outputnode.white_fsLR', 'inputnode.white'),
                    ('outputnode.pial_fsLR', 'inputnode.pial'),
                    ('outputnode.midthickness_fsLR', 'inputnode.midthickness'),
                ]),
            ])  # fmt:skip

    if config.workflow.seg in {'brainstem', 'hippocampusAmygdala', 'thalamicNuclei'}:
        ensure_mcr2019b_available()

    segmentation_wf = init_segmentation_wf(
        seg=config.workflow.seg,
        name=f'pet_{config.workflow.seg}_seg_wf',
    )
    workflow.connect(
        [
            (
                anat_fit_wf,
                segmentation_wf,
                [
                    ('outputnode.t1w_preproc', 'inputnode.t1w_preproc'),
                    ('outputnode.t1w_mask', 'inputnode.t1w_mask'),
                    ('outputnode.anat_ribbon', 'inputnode.anat_ribbon'),
                    ('outputnode.subjects_dir', 'inputnode.subjects_dir'),
                    ('outputnode.subject_id', 'inputnode.subject_id'),
                    ('outputnode.template', 'inputnode.template'),
                    ('outputnode.std2anat_xfm', 'inputnode.std2anat_xfm'),
                ],
            ),
        ]
    )

    if config.workflow.anat_only:
        return clean_datasinks(workflow)

    # Share the participant's T1w-aligned cerebellar cortex labels across PET runs.
    aparcaseg_wf = None
    if needs_aparcaseg(
        config.workflow.seg, config.workflow.ref_mask_name, config.workflow.ref_mask_index
    ):
        aparcaseg_wf = init_segs_to_native_wf(segmentation='aparc_aseg')
        workflow.connect([
            (anat_fit_wf, aparcaseg_wf, [
                ('outputnode.t1w_preproc', 'inputnode.in_file'),
                ('outputnode.subjects_dir', 'inputnode.subjects_dir'),
                ('outputnode.subject_id', 'inputnode.subject_id'),
                ('outputnode.fsnative2t1w_xfm', 'inputnode.fsnative2anat_xfm'),
            ]),
        ])  # fmt:skip

    # Append the PET section to the existing anatomical excerpt
    # That way we do not need to filter down the number of PET datasets
    pet_pre_desc = f"""
PET data preprocessing

: For each of the {len(pet_runs)} PET runs found per subject (across all
tasks and sessions), the following preprocessing steps were performed. Robust head
motion estimation and correction were {'' if not config.workflow.hmc_off else 'not '}carried out after generating a
reference image{'' if not config.workflow.hmc_off else ' from the uncorrected PET series'}, which was subsequently coregistered to the T1-weighted
anatomical image. {_build_segmentation_boilerplate(config.workflow.seg)}"""

    if config.workflow.pvc_tool and config.workflow.pvc_method:
        pet_pre_desc += _build_pvc_boilerplate(
            config.workflow.pvc_tool, config.workflow.pvc_method, config.workflow.pvc_psf
        )

    if config.workflow.ref_mask_name:
        pet_pre_desc += _build_reference_mask_boilerplate(
            config.workflow.ref_mask_name,
            config.workflow.ref_mask_index,
            extract_tac=config.workflow.level == 'full',
        )

    pet_pre_desc += '\n'

    for pet_series in pet_runs:
        pet_cache = {}
        if config.execution.derivatives:
            from petprep.utils.bids import collect_derivatives, extract_entities

            entities = extract_entities(pet_series)

            for deriv_dir in config.execution.derivatives.values():
                pet_cache.update(
                    collect_derivatives(
                        derivatives_dir=deriv_dir,
                        entities=entities,
                    )
                )
            # If baseline references are found, map them to the generic key
            if 'petref' not in pet_cache:
                pet_cache['petref'] = pet_cache.get('hmc_petref')

        pet_wf = init_pet_wf(
            pet_series=pet_series,
            precomputed=pet_cache,
        )
        if pet_wf is None:
            continue

        pet_wf.__desc__ = pet_pre_desc + (pet_wf.__desc__ or '')

        if aparcaseg_wf is not None:
            workflow.connect([
                (aparcaseg_wf, pet_wf, [
                    ('outputnode.out_file', 'inputnode.aparcaseg_file'),
                    ('select_seg.out', 'inputnode.aparcaseg_source'),
                ]),
            ])  # fmt:skip

        workflow.connect([
            (anat_fit_wf, pet_wf, [
                ('outputnode.t1w_preproc', 'inputnode.t1w_preproc'),
                ('outputnode.t1w_mask', 'inputnode.t1w_mask'),
                ('outputnode.t1w_dseg', 'inputnode.t1w_dseg'),
                ('outputnode.t1w_tpms', 'inputnode.t1w_tpms'),
                ('outputnode.subjects_dir', 'inputnode.subjects_dir'),
                ('outputnode.subject_id', 'inputnode.subject_id'),
                ('outputnode.fsnative2t1w_xfm', 'inputnode.fsnative2t1w_xfm'),
                ('outputnode.white', 'inputnode.white'),
                ('outputnode.pial', 'inputnode.pial'),
                ('outputnode.midthickness', 'inputnode.midthickness'),
                ('outputnode.anat_ribbon', 'inputnode.anat_ribbon'),
                (
                    f'outputnode.sphere_reg_{"msm" if msm_sulc else "fsLR"}',
                    'inputnode.sphere_reg_fsLR',
                ),
            ]),
            (segmentation_wf, pet_wf, [
                ('outputnode.segmentation', 'inputnode.segmentation'),
                ('outputnode.dseg_tsv', 'inputnode.dseg_tsv'),
            ]),
        ])  # fmt:skip

        if config.workflow.level == 'full':
            if template_iterator_wf is not None:
                workflow.connect([
                    (template_iterator_wf, pet_wf, [
                        ('outputnode.anat2std_xfm', 'inputnode.anat2std_xfm'),
                        ('outputnode.space', 'inputnode.std_space'),
                        ('outputnode.resolution', 'inputnode.std_resolution'),
                        ('outputnode.std_t1w', 'inputnode.std_t1w'),
                        ('outputnode.std_mask', 'inputnode.std_mask'),
                    ]),
                ])  # fmt:skip

            if select_MNI2009c_xfm is not None:
                workflow.connect([
                    (select_MNI2009c_xfm, pet_wf, [
                        ('std2anat_xfm', 'inputnode.mni2009c2anat_xfm'),
                    ]),
                ])  # fmt:skip

            # Thread MNI152NLin6Asym standard outputs to CIFTI subworkflow, skipping
            # the iterator, which targets only output spaces.
            # This can lead to duplication in the working directory if people actually
            # want MNI152NLin6Asym outputs, but we'll live with it.
            if config.workflow.cifti_output:
                workflow.connect([
                    (select_MNI6_xfm, pet_wf, [('anat2std_xfm', 'inputnode.anat2mni6_xfm')]),
                    (select_MNI6_tpl, pet_wf, [('brain_mask', 'inputnode.mni6_mask')]),
                    (anat_fit_wf, pet_wf, [
                        ('outputnode.cortex_mask', 'inputnode.cortex_mask'),
                    ]),
                    (resample_surfaces_wf, pet_wf, [
                        ('outputnode.midthickness_fsLR', 'inputnode.midthickness_fsLR'),
                    ]),
                ])  # fmt:skip

    return clean_datasinks(workflow)


def _prefix(subid):
    return subid if subid.startswith('sub-') else f'sub-{subid}'


def _stringify_sessions(session_id):
    if session_id is None:
        return None
    if isinstance(session_id, str):
        return session_id.removeprefix('ses-')
    return '_'.join(session.removeprefix('ses-') for session in session_id)


def _fix_multi_source_name(in_files, session_id=None):
    """Create a representative source name, retaining session labels when appropriate."""
    import re
    from pathlib import Path

    from nipype.utils.filemanip import filename_to_list

    if not isinstance(in_files, tuple | list):
        return in_files

    p = Path(filename_to_list(in_files)[0])
    subj = re.search(r'(?<=^sub-)[a-zA-Z0-9]+', p.name)
    suffix = re.search(r'(?<=_)\w+(?=\.)', p.name)
    if subj is None or suffix is None:
        raise AttributeError('Could not extract BIDS information')

    prefix = f'sub-{subj.group()}'
    if session_id is None:
        ses_str = None
    elif isinstance(session_id, str):
        ses_str = session_id.removeprefix('ses-')
    else:
        ses_str = '_'.join(session.removeprefix('ses-') for session in session_id)
    if ses_str:
        prefix += f'_ses-{ses_str}'

    return str(p.parent / f'{prefix}_{suffix.group()}.nii.gz')


def _subject_fs_id(subid, session_id=None):
    subject_id = subid if subid.startswith('sub-') else f'sub-{subid}'
    if session_id is None:
        ses_str = None
    elif isinstance(session_id, str):
        ses_str = session_id.removeprefix('ses-')
    else:
        ses_str = '_'.join(session.removeprefix('ses-') for session in session_id)
    if ses_str:
        subject_id = f'{subject_id}_ses-{ses_str}'
    return subject_id


def _image_geometry(image_file):
    import nibabel as nb

    img = nb.load(str(image_file))
    return img.shape[:3], img.header.get_zooms()[:3]


def _format_geometry(shape, zooms):
    shape_str = ' x '.join(str(dim) for dim in shape)
    zoom_str = ' x '.join(f'{zoom:g}' for zoom in zooms)
    return f'{shape_str} @ {zoom_str} mm'


def _is_submillimeter_anat(image_file):
    try:
        _, zooms = _image_geometry(image_file)
    except Exception as exc:  # noqa: BLE001
        config.loggers.workflow.warning(
            f'Could not inspect T1w resolution for {image_file}: {exc}'
        )
        return False

    # Match niworkflows.interfaces.freesurfer.detect_inputs, which enables
    # hires when all dimensions are at least approximately submillimeter.
    return max(zooms) < 0.95


def _freesurfer_subjects_dir():
    if config.execution.fs_subjects_dir is not None:
        return config.execution.fs_subjects_dir.absolute()
    return config.execution.output_dir / 'freesurfer'


def _detect_existing_highres_freesurfer(subject_id):
    subject_dir = _freesurfer_subjects_dir() / subject_id / 'mri'

    for filename in ('nu.mgz', 'orig.mgz', 'T1.mgz'):
        image_file = subject_dir / filename
        if not image_file.exists():
            continue
        try:
            shape, zooms = _image_geometry(image_file)
        except Exception:
            continue
        if max(zooms) < 0.95:
            return image_file, shape, zooms

    gtmseg = subject_dir / 'gtmseg.mgz'
    if gtmseg.exists():
        try:
            shape, zooms = _image_geometry(gtmseg)
        except Exception:
            pass
        else:
            if prod(shape) > 150_000_000:
                return gtmseg, shape, zooms

    return None


def _warn_about_submillimeter_recon(*, subject_id, session_id, t1w_files, pet_runs):
    if not config.workflow.run_reconall:
        return

    group = _fmt_group(subject_id, session_id)
    fs_subject_id = _subject_fs_id(subject_id, session_id)
    existing_highres = _detect_existing_highres_freesurfer(fs_subject_id)
    if existing_highres is not None:
        image_file, shape, zooms = existing_highres
        config.loggers.workflow.warning(
            f'Existing high-resolution FreeSurfer outputs were detected for {group} '
            f'({image_file.name}: {_format_geometry(shape, zooms)}). PETPrep may reuse these '
            'outputs; --no-submm-recon only affects new recon-all runs and will not downsample '
            'or rebuild an existing FreeSurfer subject. To avoid high-resolution GTM/PET '
            'resampling, use a fresh --fs-subjects-dir or rebuild the FreeSurfer subject without '
            'submillimeter reconstruction.'
        )
        return

    if not t1w_files:
        return

    t1w_file = t1w_files[0]
    if not _is_submillimeter_anat(t1w_file):
        return

    try:
        shape, zooms = _image_geometry(t1w_file)
    except Exception:
        shape = zooms = None

    t1w_desc = str(t1w_file)
    if shape is not None and zooms is not None:
        t1w_desc = f'{t1w_file} ({_format_geometry(shape, zooms)})'

    pet_count = len(pet_runs) if pet_runs else 0
    if config.workflow.hires:
        config.loggers.workflow.warning(
            f'Submillimeter FreeSurfer reconstruction is enabled for {group}; the first '
            f'T1w image is {t1w_desc}. This may produce very large nu.mgz/gtmseg.mgz grids '
            f'and require tens of GB when resampling {pet_count} PET run(s) into anatomical '
            'space, especially with --seg gtm. Remove --submm-recon or use a 1 mm T1w if '
            'high-resolution PET/anat outputs are not required.'
        )
    else:
        config.loggers.workflow.warning(
            f'Submillimeter T1w image detected for {group}: {t1w_desc}. PETPrep will run '
            'FreeSurfer without submillimeter reconstruction by default to avoid very large '
            'anatomical/GTM grids during PET resampling. Use --submm-recon to opt in.'
        )


def _fmt_group(subject_id, session_id=None):
    ses_str = _stringify_sessions(session_id)
    return f'sub-{subject_id}' + (f'/ses-{ses_str}' if ses_str else '')


def _session_bids_filters(session_id):
    bids_filters = deepcopy(config.execution.bids_filters or {})
    if config.workflow.subject_anatomical_reference != 'sessionwise' or session_id is None:
        return bids_filters

    for datatype in ('t1w', 't2w', 'flair', 'roi', 'pet'):
        bids_filters[datatype] = {
            **bids_filters.get(datatype, {}),
            'session': session_id,
        }
    return bids_filters


def clean_datasinks(workflow: pe.Workflow) -> pe.Workflow:
    # Overwrite ``out_path_base`` of smriprep's DataSinks
    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).interface.out_path_base = ''
    return workflow
