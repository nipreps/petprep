import nibabel as nib
import numpy as np
from nibabel.processing import fwhm2sigma
from scipy.ndimage import gaussian_filter
from skimage.morphology import ball, binary_dilation, binary_erosion


def reference_mask_segmentation_name(segmentation: str) -> str:
    """Return the preset configuration key for a CLI segmentation name."""
    return 'wm' if segmentation == 'wmparc' else segmentation


def generate_reference_region(
    seg_img: nib.Nifti1Image,
    config: dict,
    gm_probseg_img: nib.Nifti1Image | None = None,
    aparcaseg_img: nib.Nifti1Image | None = None,
) -> nib.Nifti1Image:
    """Generate a reference region using a flexible config.

    Config keys:
        - refmask_indices (list[int]): Labels to include in the reference region.
        - exclude_indices (list[int], optional): Labels to subtract (after dilation).
        - erode_by_voxels (int, optional): Number of voxels to erode the target region.
        - dilate_by_voxels (int, optional): Dilation radius for excluded regions.
        - smooth_fwhm_mm (float, optional): FWHM for smoothing the target region.
        - target_volume_ml (float, optional): Keep only the top N voxels by smoothed value.
        - gm_prob_threshold (float, optional): Threshold the final mask using a
          gray matter probability map. Requires ``gm_probseg_img``.
        - superior_indices (list[int], optional): Compare the smoothed inferior
          (``refmask_indices``) and superior atlas masks at ``smooth_fwhm_mm``.
          Retain inferior-dominant voxels within ``cerebellar_cortex_indices``
          of the participant's aligned FreeSurfer ``aparcaseg_img``.

    Returns:
        nib.Nifti1Image: Final reference mask.
    """

    data = np.rint(seg_img.get_fdata()).astype(int)
    affine = seg_img.affine
    header = seg_img.header
    zooms = np.asarray(header.get_zooms()[:3], dtype=float)
    voxel_vol_mm3 = float(np.prod(zooms))

    # Step 1: Create binary target mask
    mask = np.isin(data, config['refmask_indices']).astype(np.uint8)

    if 'superior_indices' in config:
        if aparcaseg_img is None:
            raise ValueError(
                'The inferior cerebellum preset requires a FreeSurfer aparc+aseg image'
            )
        if aparcaseg_img.shape != seg_img.shape or not np.allclose(aparcaseg_img.affine, affine):
            raise ValueError('The aparc+aseg image and atlas must be on the same anatomical grid')

        # Baker et al. assign each cerebellar cortex voxel to the partition
        # with greater local support, including cortex just outside the atlas.
        sigma = fwhm2sigma(config['smooth_fwhm_mm']) / zooms
        superior = np.isin(data, config['superior_indices'])
        inferior_weight = gaussian_filter(mask, sigma, output=np.float32, mode='constant')
        superior_weight = gaussian_filter(superior, sigma, output=np.float32, mode='constant')
        cortex = np.isin(np.asanyarray(aparcaseg_img.dataobj), config['cerebellar_cortex_indices'])
        mask = (cortex & (inferior_weight > superior_weight)).astype(np.uint8)

    # Step 2: Optional erosion
    if 'erode_by_voxels' in config and config['erode_by_voxels'] > 0:
        mask = binary_erosion(mask, ball(config['erode_by_voxels'])).astype(np.uint8)

    # Step 3: Optional exclusion
    if config.get('exclude_indices'):
        exclude = np.isin(data, config['exclude_indices'])  # bool mask
        if 'dilate_by_voxels' in config and config['dilate_by_voxels'] > 0:
            exclude = binary_dilation(exclude, ball(config['dilate_by_voxels']))
        mask[exclude] = 0

    # Step 4: Optional smoothing + volume constraint
    if 'smooth_fwhm_mm' in config and 'target_volume_ml' in config:
        smooth_fwhm_mm = float(config['smooth_fwhm_mm'])
        target_volume_ml = float(config['target_volume_ml'])
        if not np.isfinite(smooth_fwhm_mm) or smooth_fwhm_mm < 0:
            raise ValueError('smooth_fwhm_mm must be finite and non-negative')
        if not np.isfinite(target_volume_ml) or target_volume_ml < 0:
            raise ValueError('target_volume_ml must be finite and non-negative')

        if mask.any():
            target_voxels = int((target_volume_ml * 1000.0) / voxel_vol_mm3)
            mask_indices = np.flatnonzero(mask > 0)
            if target_voxels == 0:
                mask = np.zeros(mask.shape, dtype=np.uint8)
            elif target_voxels < mask_indices.size:
                sigma = fwhm2sigma(smooth_fwhm_mm) / zooms
                smoothed = gaussian_filter(mask.astype(np.float32), sigma=sigma)
                order = np.argsort(-smoothed.ravel()[mask_indices], kind='stable')
                mask = np.zeros(mask.shape, dtype=np.uint8)
                mask.flat[mask_indices[order[:target_voxels]]] = 1

    # Step 5: Optional gray matter probability thresholding
    if gm_probseg_img is not None and 'gm_prob_threshold' in config:
        gm_prob = gm_probseg_img.get_fdata()
        if gm_prob.shape != mask.shape:
            raise ValueError('gm_probseg_img does not match segmentation shape')
        mask = (mask > 0) & (gm_prob >= config['gm_prob_threshold'])
        mask = mask.astype(np.uint8)

    return nib.Nifti1Image(mask, affine, header)


def mask_to_stats(mask_file: str, mask_name: str) -> str:
    """Generate a TSV table of morphological statistics from a binary mask."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np
    import pandas as pd

    mask_file = Path(mask_file)
    img = nb.load(mask_file)
    data = img.get_fdata() > 0
    voxel_vol_mm3 = np.prod(img.header.get_zooms())
    volume_mm3 = float(data.sum() * voxel_vol_mm3)

    df = pd.DataFrame(
        {
            'index': [1],
            'name': [mask_name],
            'volume-mm3': [volume_mm3],
        }
    )

    out_file = mask_file.with_suffix('.tsv')
    df.to_csv(out_file, sep='\t', index=False)
    return str(out_file)
