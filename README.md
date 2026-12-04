# MS-KNet: multi-scale transformer for blind blur-kernel estimation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eqtedaei/MS-KNet/blob/main/MSKNet_Colab.ipynb)

MS-KNet estimates the blur kernel of a single blurry photo (blind) with a coarse-to-fine transformer (3 pyramid levels,
shared 3+3-layer transformer, physics-based refinement head, 17.06 M parameters, ~0.1 s per image on a GPU).
The estimated kernel is then used by the FHLP non-blind solver to deblur the image.
Course project, Deep Learning for Visual Computing, INF-UFRGS.

## Try it on your images
**Colab (no installation):** click the badge above, run all cells, upload your photos.

**Locally**
```bash
git clone https://github.com/YOUR_USER/MS-KNet && cd MS-KNet
pip install -r requirements.txt
# download msknet_ms4.pt from the Releases page into weights/  (infer.py also does it automatically)
python infer.py --input my_photo.jpg          # or a folder
```
Outputs in `results/`: `*_deblurred.png`, `*_kernel.png`, `*_kernel.npy`, `*_panel.png` (blurry | deblurred | kernel).
Useful options: `--max_side 1024` (downscale big images; FHLP is the slow part, a CPU works but is slower), `--clean 0.03` (kernel clean-up), `--lam`, `--alpha`.
Works best on uniform (spatially invariant) blur, images of at least 96 px on the short side.

## Repository
```
infer.py            run MS-KNet + FHLP on your own images
MSKNet_Colab.ipynb  Colab demo
msknet/
  net.py            model construction + coarse-to-fine cascade
  model_ms2.py, model_ms4.py   network (ms4 = final architecture)
  pyramid2.py, fftconv.py, tvadmm.py, metrics.py, kernels*.py, utils_test.py   helpers
  deblur.py         FHLP non-blind deconvolution (Python port) + shift-compensated PSNR/SSIM
  train_ms2.py, data_ms2.py     training (optional)
  test_ms2.py, tv_admm_ref.py   benchmark evaluation (optional)
```

## Training and benchmark evaluation (optional)
Run inside `msknet/`. Final model: `--arch ms4`, 3 levels, canvases 113/57/29, crops per level 2 2 3, Wiener latent, 30 epochs.
```bash
python train_ms2.py --train_dir <COCO train images> --val_dir <COCO val images> --run ms4 --arch ms4 \
       --ncrops 2 2 3 --lam_kgrad 0.5 --epochs 30 --bs 32
python test_ms2.py --run runs/ms4 --manifest <benchmarks/manifest.csv>
```
Training uses synthetic blur: random camera-shake / real kernels applied to COCO crops. The exact hyper-parameters of the released
checkpoint are in the paper; check them against `runs/ms4/config.json` before retraining.

## Results (shift-compensated PSNR / SSIM)
| Dataset | Blurry | MS-KNet |
|---|---|---|
| Lai (100) | 16.09 / 0.432 | 19.88 / 0.611 |
| Köhler (48) | 23.50 / 0.670 | 25.02 / 0.696 |

## License
MIT. The FHLP solver is a port of Krishnan & Fergus, NIPS 2009.
