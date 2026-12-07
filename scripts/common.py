"""Shared definitions for the OR dataset build. Source datasets are read-only."""
SRC = "/scratch/htc/skhawari/Hackathon MedTech"
W = "/scratch/htc/skhawari/medtech_or"
DS = W + "/or_dataset_v1"
FF = "/scratch/htc/skhawari/envs/medtech/tools/bin"
HEIF = "/scratch/htc/skhawari/envs/medtech/pylibs/heif"
# group -> (source file, session, device, lens, colour, f_prior_px (long-side based estimate), camera model)
VIDEOS = {
    "sam_v_113519": ("Dataset 2/20261204_113519.mp4", "S1", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "sam_v_113650": ("Dataset 2/20261204_113650.mp4", "S1", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "sam_v_113804": ("Dataset 2/20261204_113804.mp4", "S1", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "ip14_v_8771": ("Dataset 1/IMG_8771.MOV", "S3", "iPhone 14 Pro Max", "main 6.86mm 24mm-eq", "bt709", 2800, "OPENCV"),
    "ip14_v_8773": ("Dataset 1/IMG_8773.MOV", "S3", "iPhone 14 Pro Max", "main 6.86mm 24mm-eq", "bt709", 2800, "OPENCV"),
    "sam_v_151559": ("Dataset 2/20261204_151559.mp4", "S4", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "sam_v_151946": ("Dataset 2/20261204_151946.mp4", "S4", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "sam_v_152254": ("Dataset 2/20261204_152254.mp4", "S4", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "sam_v_152404": ("Dataset 2/20261204_152404.mp4", "S4", "Galaxy S25 Ultra", "main 23mm-eq", "hlg", 1350, "OPENCV"),
    "ip18_v_0335": ("Dataset_3/IMG_0335.MOV", "S5", "iPhone 18 Pro", "ultra-wide 2.22mm 13mm-eq", "bt709", 1620, "OPENCV"),
    "ip18_v_0336": ("Dataset_3/IMG_0336.MOV", "S5", "iPhone 18 Pro", "ultra-wide 2.22mm 13mm-eq", "bt709", 1620, "OPENCV"),
    "ip18_v_0337": ("Dataset_3/IMG_0337.MOV", "S5", "iPhone 18 Pro", "ultra-wide 2.22mm 13mm-eq", "bt709", 1620, "OPENCV"),
    "ip18_v_0338": ("Dataset_3/IMG_0338.MOV", "S5", "iPhone 18 Pro", "ultra-wide 2.22mm 13mm-eq", "bt709", 1620, "OPENCV"),
    "ip18_v_0415": ("Dataset_3/IMG_0415.MOV", "S5", "iPhone 18 Pro", "ultra-wide 2.22mm 13mm-eq", "bt709", 1620, "OPENCV"),
}
