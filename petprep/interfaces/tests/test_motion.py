from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import nibabel as nb
import numpy as np
import pytest
from imageio import v2 as imageio
from matplotlib.figure import Figure

from petprep.interfaces.motion import MotionPlot


def _write_image(path: Path, shape):
    data = np.linspace(0, 1, int(np.prod(shape)), dtype=float).reshape(shape)
    img = nb.Nifti1Image(data, np.eye(4))
    img.to_filename(path)
    return path


def _fake_display(array):
    display = Mock(spec_set=['savefig', 'close'])
    display.savefig.side_effect = lambda filename: imageio.imwrite(filename, array)
    return display


def test_motion_plot_builds_svg(tmp_path, monkeypatch):
    orig_path = _write_image(tmp_path / 'orig.nii.gz', (4, 4, 4, 2))
    corr_path = _write_image(tmp_path / 'corr.nii.gz', (4, 4, 4, 2))

    plot_calls = []

    def fake_plot_epi(img, **kwargs):
        height = 10 if len(plot_calls) % 2 == 0 else 6
        array = np.ones((height, 8, 3), dtype=np.uint8) * 255
        plot_calls.append(kwargs)
        return _fake_display(array)

    monkeypatch.setattr('petprep.interfaces.motion.plot_epi', fake_plot_epi)

    motion = MotionPlot()
    motion.inputs.original_pet = str(orig_path)
    motion.inputs.corrected_pet = str(corr_path)
    motion.inputs.duration = 0.05

    result = motion.run(cwd=tmp_path)
    svg_file = Path(result.outputs.svg_file)

    content = svg_file.read_text()
    assert 'frame-0' in content
    assert 'animation-delay: 0.05s' in content
    assert len(plot_calls) == 4
    assert plot_calls[0]['vmin'] == plot_calls[1]['vmin']
    assert plot_calls[0]['vmax'] == plot_calls[1]['vmax']
    assert plot_calls[2]['vmin'] == plot_calls[3]['vmin']
    assert plot_calls[2]['vmax'] == plot_calls[3]['vmax']


@pytest.mark.parametrize('fail_save', [False, True])
def test_motion_plot_closes_its_figures(tmp_path, monkeypatch, fail_save):
    img_path = str(_write_image(tmp_path / 'pet.nii.gz', (12, 12, 12, 2)))
    motion = MotionPlot(original_pet=img_path, corrected_pet=img_path)
    initial_figures = set(plt.get_fignums())
    other_figure = plt.figure()
    existing_figures = initial_figures | {other_figure.number}
    savefig = Figure.savefig

    def save_frame(figure, *args, **kwargs):
        assert len(set(plt.get_fignums()) - existing_figures) <= 1
        if fail_save:
            raise OSError('frame write failed')
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', save_frame)
    try:
        if fail_save:
            with pytest.raises(OSError, match='frame write failed'):
                motion.run(cwd=tmp_path)
        else:
            result = motion.run(cwd=tmp_path)
            assert Path(result.outputs.svg_file).is_file()

        assert set(plt.get_fignums()) == existing_figures
    finally:
        for number in set(plt.get_fignums()) - initial_figures:
            plt.close(number)


def test_compute_display_params_handles_single_frame(tmp_path):
    img_path = _write_image(tmp_path / 'single.nii.gz', (5, 5, 5))

    motion = MotionPlot()
    mid_img, cut_coords, vmin, vmax = motion._compute_display_params(str(img_path))

    assert mid_img.ndim == 3
    assert len(cut_coords) == 3
    assert vmin <= vmax


def test_load_framewise_displacement_variants(tmp_path):
    fd_path = tmp_path / 'fd.tsv'
    fd_path.write_text('framewise_displacement\n0.1\n0.2\n')

    motion = MotionPlot()
    values = motion._load_framewise_displacement(str(fd_path))
    assert np.allclose(values, [0.1, 0.2])

    fd_path.write_text('FD\n0.0\n')
    values = motion._load_framewise_displacement(str(fd_path))
    assert np.allclose(values, [0.0])

    fd_path.write_text('other\n1.0\n')
    with pytest.raises(ValueError):
        motion._load_framewise_displacement(str(fd_path))


def test_build_animation_includes_fd_plot(tmp_path, monkeypatch):
    orig_path = _write_image(tmp_path / 'orig.nii.gz', (4, 4, 4, 3))
    corr_path = _write_image(tmp_path / 'corr.nii.gz', (4, 4, 4, 3))
    fd_path = tmp_path / 'fd.tsv'
    fd_path.write_text('FD\n0\n0\n')

    def fake_plot_epi(img, **kwargs):
        array = np.ones((8, 8, 3), dtype=np.uint8) * 255
        return _fake_display(array)

    monkeypatch.setattr('petprep.interfaces.motion.plot_epi', fake_plot_epi)

    motion = MotionPlot()
    motion.inputs.original_pet = str(orig_path)
    motion.inputs.corrected_pet = str(corr_path)
    motion.inputs.fd_file = str(fd_path)
    motion.inputs.duration = 0.01

    result = motion.run(cwd=tmp_path)
    svg_file = Path(result.outputs.svg_file)
    content = svg_file.read_text()

    assert 'fd-plot' in content
    assert 'FD (mm)' in content
    assert 'frame-2' not in content  # limited to FD length


def test_compute_crop_slices_returns_none_without_positive(tmp_path, monkeypatch):
    img_path = tmp_path / 'zeros.nii.gz'
    img = nb.Nifti1Image(np.zeros((4, 4, 4), dtype=float), np.eye(4))
    img.to_filename(img_path)

    def raise_error(_img):
        raise RuntimeError

    monkeypatch.setattr('petprep.interfaces.motion.compute_epi_mask', raise_error)

    motion = MotionPlot()
    result = motion._compute_crop_slices(nb.load(str(img_path)))

    assert result is None


def test_largest_connected_component_selects_largest():
    motion = MotionPlot()
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[0, 0, 0] = True
    mask[1:3, 1:3, 1] = True

    largest = motion._largest_connected_component(mask)

    assert largest.sum() == 4
    assert largest[0, 0, 0] == 0


def test_crop_img_adjusts_affine():
    motion = MotionPlot()
    data = np.ones((4, 4, 4), dtype=float)
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    img = nb.Nifti1Image(data, affine)

    cropped = motion._crop_img(img, (slice(1, 3), slice(0, 2), slice(2, 4)))

    assert np.allclose(cropped.affine[:3, 3], [2.0, 0.0, 8.0])


def test_crop_img_adjusts_affine_for_oriented_image():
    motion = MotionPlot()
    data = np.ones((4, 4, 4), dtype=float)
    affine = np.array(
        [
            [0.0, -2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    img = nb.Nifti1Image(data, affine)

    cropped = motion._crop_img(img, (slice(1, 3), slice(0, 2), slice(2, 4)))

    assert np.allclose(cropped.affine[:3, 3], [0.0, 2.0, 6.0])


def test_merge_crop_slices_uses_union():
    motion = MotionPlot()
    merged = motion._merge_crop_slices(
        (slice(2, 8), slice(4, 9), slice(1, 5)),
        (slice(1, 6), slice(5, 10), slice(0, 7)),
    )

    assert merged == (slice(1, 8), slice(4, 10), slice(0, 7))
