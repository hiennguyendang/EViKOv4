# Dataset placement

This folder is a mount point for locally supplied, authorized data. The MRI
volumes and the clinical label CSV are deliberately not distributed by Git.

For the R1 experiments, place the CSV at
`data/unified_xray_mri_label.csv` and the MRI files under
`data/SAG_3D_DESS_v2_full/MRI_Numpy/`, or pass their absolute paths to the
training and ensemble commands. The canonical CSV SHA256 is
`b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a`.
