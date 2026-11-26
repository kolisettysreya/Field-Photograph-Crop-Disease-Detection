# Tomato Leaf Field-Photo Screening Prototype

Semester VII / Capstone Project I implementation scaffold for the paper's tomato
leaf disease screening problem. The prototype trains compact PyTorch image
classifiers, compares two model families, checks image quality, can abstain, and
provides a Grad-CAM class-activation overlay. It is an experiment, not a
farm-validated diagnosis tool.

The app displays `No disease found` when a sufficiently confident prediction
matches the dataset's healthy-tomato-leaf class. Uncertain predictions remain
`Unsure`. Other crops and unrelated images are not model classes and may be
misclassified; reliable out-of-scope rejection requires representative
negative examples and separate evaluation.

## What is actually in the workspace

The supplied dataset contains 18,160 images in each of `tomato/colour`,
`tomato/grayscale`, and `tomato/segmented`, with ten class folders per view.
Only `tomato/colour` is used as the canonical source. The grayscale and
segmented trees are derived views, not independent observations. This data has
no lesion bounding boxes or farm/device provenance. The paper's introduction
mentions nine classes; this implementation follows the ten classes present in
the supplied dataset. See `docs/gate-1-engineering-contract.md` before treating
that scope as approved.

## Technology choices

- Python, PyTorch and torchvision for training and inference.
- MobileNetV3-Small and EfficientNet-B0 as comparable compact CNN candidates.
- Streamlit for a local, offline-capable upload demo.
- Pillow and NumPy for aspect-ratio-preserving input geometry and deterministic
  corruption fixtures.
- Temperature scaling and a validation-selected confidence threshold for
  selective prediction, with a 90% minimum confidence floor. The threshold is
  empirical and does not protect against confidently misclassified,
  out-of-scope images.

No pretrained weights are downloaded unless `--pretrained` is explicitly used.
The installed CPU environment can run the code, but full training may take
substantial time. For a transfer-learning run, the selected weights must
already be cached or internet access must be available.

Training augments strong illumination/contrast shifts, orientation, blur,
sensor noise and partial occlusion to exercise capture variation. It uses
class-weighted, label-smoothed loss,
validation macro accuracy for learning-rate reduction and early stopping, and
retains the best validation checkpoint. With `-Pretrained`, the classifier
learns at a higher rate than the backbone to reduce destructive fine-tuning.
Validation loss and accuracy history are saved in the checkpoint to make
overfitting visible. These measures cannot replace independent field data.

## Setup and run

From the project root, run the setup action to create a Python 3.12 environment
and install dependencies:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\run_project.ps1 -Action Setup
```

Run the full test, train, evaluation, and local website workflow:

```powershell
.\run_project.ps1 -Action All
```

`All` trains both candidates for up to 20 epochs (with early stopping),
evaluates each full test split, and starts the Streamlit server. It can take a
long time on CPU. To run stages
separately, use `-Action Test`, `-Action Train`, `-Action Evaluate`, or
`-Action Serve`. `-Architecture mobilenet_v3_small` or
`-Architecture efficientnet_b0` selects one candidate for `Train`/`Evaluate`;
`-Epochs 30` raises the maximum training duration; validation-based early
stopping may end training sooner. Use `-Pretrained` for ImageNet weights
(recommended when available), `-Patience 5` to set the early-stopping patience,
and `-LearningRate 0.0001` to override the backbone learning rate (and set the
classifier rate to ten times that value when pretrained weights are used).
Evaluation JSON/CSV files are written under
`artifacts/evaluation/`. By default, the script reads `tomato\colour`;
`-DataRoot "D:\path\to\other\class-folders"` selects another dataset root.
Use `-Threads 2` on a busy or low-core machine. The selected Python can be
overridden with `-PythonPath "C:\path\to\python.exe"`.

Add `--pretrained` to either training command when torchvision's ImageNet-1K
weights are available. Pretrained fine-tuning uses `1e-4` for the backbone and
`1e-3` for the classifier by default; `--learning-rate` sets the backbone rate
and the classifier rate is set to ten times that value. From-scratch training
uses `1e-3` for all layers. For a quick
evaluation smoke run after training, pass `--limit-per-class 5` to the
evaluator; do not use that limited run as a reported baseline. `--data-root`
can point at a different
class-folder dataset. The training/evaluation split is deterministic and
stratified by class; only one image view enters the split.

Run focused tests without installing a test framework:

```powershell
python -m unittest discover -s tests -v
```

## Evaluation output and limits

The evaluator writes a JSON report and CSV of accepted misclassifications to
`artifacts/evaluation/`. It reports clean curated accuracy, accuracy for five
deterministic synthetic corruption slices, curated-minus-synthetic accuracy
gap, coverage/selective accuracy, expected abstention correctness, critical
slice accepted-error rate, latency, checkpoint size, parameter count and
process-memory delta. A generated report sets
`independent_field_validation` to `null` because the workspace contains no
independently collected or annotated farm-photo set.

Synthetic brightness, blur, noise and occlusion are controlled proxies, not
evidence of performance on real smartphones or farms. A corruption retains its
source class label for the oracle fixture; severe scenes are predeclared as
expected abstentions for the prototype metric. Calibrate those rules with
agronomists and real capture failures before deployment. Grad-CAM is a
class-activation explanation, not lesion segmentation or validated
localization. Do not prescribe treatment from its output.

See [Gate 1 engineering contract](docs/gate-1-engineering-contract.md),
[Gate 2 evaluation protocol](docs/gate-2-evaluation-protocol.md),
[capture and annotation guide](docs/capture-and-annotation.md), and
[failure log](docs/failure-log.md). Neither capstone gate should be marked
approved until its outstanding human and independent-field evidence is
collected.
