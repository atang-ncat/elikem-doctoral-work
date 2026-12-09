"""Paper 4: Harvard-Oxford regions in OASIS-1 atlas (T88_111) space, built once.

Runs in the isolated environment data/raw/venv_reg (antspyx, nilearn), so the
project's numpy/scipy stay as Papers 1-3 used them:

    data/raw/venv_reg/bin/python src/paper4_atlas.py

Steps (no diagnosis labels are read):
  1. group template: mean of every MR1 session's brain-masked atlas image
     (PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc), each scaled to mean 1
     inside its brain mask;
  2. register the MNI152 1 mm template (nilearn) to the group template with
     ANTs SyN (affine + deformable);
  3. carry the Harvard-Oxford max-probability atlases (thr25, 1 mm) with the
     same transform, nearest-label interpolation;
  4. write one region volume in T88_111 space (codes in REGIONS) and a QC
     figure.

Orientation: the T88 Analyze header gives an LAS affine; axis order and the
anterior/superior directions were checked against MNI by eye. Left/right is
not checked, which does not matter because every region is bilateral.

Writes data/raw/oasis1/derived/{t88_mean.nii.gz, t88_regions.nii.gz,
mni_to_t88_*} and reports/paper4/masks/atlas_qc.png, atlas_regions.csv
"""

import glob
from pathlib import Path

import ants
import matplotlib
import nibabel as nib
import numpy as np
from nilearn import datasets

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oasis1"
DER = RAW / "derived"
REP = ROOT / "reports" / "paper4" / "masks"

# code: (name, atlas, label indices) ; sub = subcortical, cort = cortical
REGIONS = {
    3: ("hippocampus", "sub", [9, 19]),
    4: ("amygdala", "sub", [10, 20]),
    5: ("parahippocampal", "cort", [34, 35]),
    6: ("lateral_ventricles", "sub", [3, 14]),
    7: ("precentral", "cort", [7]),
    8: ("occipital", "cort", [22, 23, 48]),
}


def to_ants(img, name):
    """antspyx 0.6 has no from_nibabel: go through a NIfTI file in derived/."""
    path = DER / f"{name}.nii.gz"
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj).squeeze().astype(np.float32), img.affine), path)
    return ants.image_read(str(path))


def main():
    DER.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(RAW / "disc" / "*" / "OAS1_*_MR1" / "PROCESSED" / "MPRAGE" / "T88_111"
                                 / "*_t88_masked_gfc.hdr")))
    acc, aff = None, None
    for f in files:
        im = nib.load(f)
        a = np.asarray(im.dataobj).squeeze().astype(np.float32)
        a = a / a[a > 0].mean()
        acc = a if acc is None else acc + a
        aff = im.affine
    mean = nib.Nifti1Image(acc / len(files), aff)
    nib.save(mean, DER / "t88_mean.nii.gz")
    print(f"template from {len(files)} MR1 sessions")

    fixed = ants.image_read(str(DER / "t88_mean.nii.gz"))
    mni = datasets.load_mni152_template(resolution=1)
    moving = to_ants(mni, "mni152_1mm")
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyN",
                            outprefix=str(DER / "mni_to_t88_"), random_seed=20261209)
    warped = reg["warpedmovout"].numpy()
    f_np = fixed.numpy()
    m = f_np > 0.1
    r = np.corrcoef(warped[m], f_np[m])[0, 1]

    atl = {"sub": datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=str(RAW / "atlas")),
           "cort": datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=str(RAW / "atlas"))}
    lab = {}
    for k, a in atl.items():
        img = a.maps if not isinstance(a.maps, str) else nib.load(a.maps)
        src = to_ants(img, f"ho_{k}_mni")
        lab[k] = ants.apply_transforms(fixed, src, reg["fwdtransforms"],
                                       interpolator="genericLabel").numpy().astype(int)
    out = np.zeros(f_np.shape, np.uint8)
    rows = []
    for code, (name, which, ids) in REGIONS.items():
        sel = np.isin(lab[which], ids) & (out == 0)
        out[sel] = code
        rows.append(f"{code},{name},{which},{'+'.join(map(str, ids))},{int(sel.sum())}")
    nib.save(nib.Nifti1Image(out, aff), DER / "t88_regions.nii.gz")
    (REP / "atlas_regions.csv").write_text("code,region,atlas,ho_labels,voxels_t88\n" + "\n".join(rows) + "\n")
    (REP / "atlas_registration.txt").write_text(
        f"MR1 sessions in template: {len(files)}\n"
        f"MNI152 -> template, SyN: correlation inside template brain = {r:.3f}\n")
    print(f"registration correlation {r:.3f}")

    # QC: three axial and one coronal level of the template with region outlines
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    cmap = plt.get_cmap("tab10")
    hip_y = int(np.median(np.where(out == 3)[1])) if (out == 3).any() else f_np.shape[1] // 2
    for i, z in enumerate([60, 75, 95]):
        ax[i].imshow(f_np[:, :, z].T, origin="lower", cmap="gray")
        for code in REGIONS:
            if (out[:, :, z] == code).any():
                ax[i].contour((out[:, :, z] == code).T, levels=[0.5], colors=[cmap(code)], linewidths=0.7)
        ax[i].set_title(f"axial z={z}")
    ax[3].imshow(f_np[:, hip_y, :].T, origin="lower", cmap="gray")
    for code in REGIONS:
        if (out[:, hip_y, :] == code).any():
            ax[3].contour((out[:, hip_y, :] == code).T, levels=[0.5], colors=[cmap(code)], linewidths=0.7)
    ax[3].set_title(f"coronal y={hip_y}")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    h = [plt.Line2D([], [], color=cmap(c)) for c in REGIONS]
    fig.legend(h, [REGIONS[c][0] for c in REGIONS], loc="lower center", ncol=6, fontsize=8)
    fig.savefig(REP / "atlas_qc.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
