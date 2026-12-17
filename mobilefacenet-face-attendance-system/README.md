# Face recognition attendance system with a modified MobileFaceNet

Code, trained weights and evaluation notebooks accompanying the paper
"Real-Time Face Recognition Attendance System with a Modified MobileFaceNet and Web-Based Monitoring".

The repository contains

* the MobileFaceNet variant with a 512-dimensional embedding (refinement block, flatten, linear layer, LayerNorm) and its trained weights,
* a detection and alignment pipeline based on the SCRFD detectors of the InsightFace model zoo, implemented with onnxruntime, OpenCV and NumPy,
* the notebooks used for the pair evaluation, one-to-many identification, video evaluation, robustness and speed measurements, and the ablation study,
* the Streamlit and Redis web application.

The student images and the classroom video contain identifiable biometric data and are not distributed.

## Repository layout

```
evaluation/     model definition, pipeline modules, config.json, notebooks, trained weights
  models/       MobileFaceNet512_model.pth (SHA-256 in SHA256SUMS.txt)
  Dataset/      expected location of the student images (not included)
  Video/        expected location of the classroom video (not included)
webapp/         Streamlit application (Home.py) and recognition.py
scripts/        anonymise_pairs.py
```

## Installation

Python 3.11 is recommended.

```
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The `insightface` package is not required. Notebook `00_setup_check.ipynb` downloads the InsightFace model packs
(`buffalo_sc`, `buffalo_l`) used for the detectors and the pretrained reference recognisers.
Those models are distributed by the InsightFace project under its own terms.

## Evaluation

All settings are in `evaluation/config.json`. Start Jupyter inside `evaluation/` and run the notebooks in order.
Every notebook writes its tables, figures, settings and logs to `evaluation/outputs/<step>/`.

| notebook | content |
|---|---|
| `00_setup_check` | folder check, model download, checksums, detector test |
| `01_detect_and_align` | augmented copies (logged parameters), detection and alignment of all images |
| `02_embeddings` | embeddings of the proposed model (BGR and RGB input) and of two pretrained references |
| `03_pair_evaluation` | five random pair sets, ROC/AUC/EER, development threshold, student-level confidence intervals, McNemar and paired t-tests, failure cases |
| `04_identification_1toN` | one-to-many identification with K enrolment images |
| `05_video_evaluation` | classroom video, three pipelines, threshold and enrolment sweeps, speed |
| `06_robustness_speed_matching` | simulated degradations, stage times, matching cost, parallel streams, Redis round-trip time |
| `Kaggle_ablation_training` | training of the ablation variants A-F on a CASIA-WebFace subset (GPU) |
| `07_ablation_evaluation` | evaluation of the retrained variants on the student images |

Expected data layout: `evaluation/Dataset/<student>/<image>.jpg` (original images only) and, for notebook 05,
`evaluation/Video/classroom.mp4` with `evaluation/Video/video_subjects.csv`.

## Model

* Backbone: MobileFaceNet with bottleneck settings [t, c, n, s] = [2,64,5,2], [4,128,1,2], [2,128,6,1], [4,128,1,2], [2,128,2,1].
* Head: 1x1 convolution 128 to 512 (BatchNorm, ReLU6), 1x1 convolution 512 to 512 (BatchNorm, PReLU), 1x1 convolution 512 to 64 (PReLU), flatten (3,136), linear 3,136 to 512, LayerNorm.
* 2,811,586 parameters, 249.8 million multiply-accumulate operations per 112 x 112 face.
* Input: aligned 112 x 112 face, RGB, scaled to [-1, 1] with mean 0.5 and standard deviation 0.5. The notebooks report both RGB and BGR input (the order returned by OpenCV).
* Output: 512-dimensional embedding, compared by cosine similarity with a fixed threshold of 0.5.
* Training: ArcFace loss (margin 0.5, scale 64) on CASIA-WebFace. The training log of the 100-epoch run was not archived; the retrained ablation variants are reproducible with `Kaggle_ablation_training.ipynb`.

The checksum of the weights is listed in `SHA256SUMS.txt`:

```
sha256sum -c SHA256SUMS.txt
```

## Web application

See `webapp/README.md`. Redis credentials are read from environment variables and are not part of the code.

## Pair lists

The pair lists written by notebook 03 contain student folder names. `scripts/anonymise_pairs.py` replaces the names and file names by
anonymous identifiers before the lists are shared:

```
python scripts/anonymise_pairs.py evaluation/outputs/03_pair_evaluation pairs_anonymised
```

## Licence

The code is released under the MIT licence (see `LICENSE`). The trained weights are released for research use together with the code.
CASIA-WebFace and the InsightFace models keep their own licences.
