# CP1 Gate 2: Reproducible Reference and Vertical Slice

**Status: runnable implementation with curated and synthetic-proxy results
recorded; independent field validation remains outstanding.** Existing
checkpoints and reports are available under `artifacts/`. These are supplied-
dataset results, not evidence of farm performance.

## Reference approaches and trade-off

Run both candidates with the same data root, seed, epoch count, batch size and
pretraining choice:

1. torchvision MobileNetV3-Small.
2. torchvision EfficientNet-B0.

The trade-off is mobile-oriented model/resource cost versus predictive quality
and selective behavior. Capture overall/macro/per-class accuracy, coverage,
selective accuracy, critical-scene failure rate, per-image latency, parameter
count and checkpoint size from each generated report. Existing reports provide
curated-data baselines; rerun both candidates with the updated recipe before
making a model selection. The preferred MobileNet-first default is not an
evidence-based claim of superior performance.

## Reproduction commands

```powershell
python -m tomato_disease.train --architecture mobilenet_v3_small --epochs 20 --seed 42 --pretrained
python -m tomato_disease.train --architecture efficientnet_b0 --epochs 20 --seed 42 --pretrained
python -m tomato_disease.evaluate --checkpoint artifacts/checkpoints/mobilenet_v3_small.pt --seed 42
python -m tomato_disease.evaluate --checkpoint artifacts/checkpoints/efficientnet_b0.pt --seed 42
python -m unittest discover -s tests -v
```

`--pretrained` uses torchvision ImageNet-1K weights and may require a one-time
network download. Record that choice in the experiment log. Pretrained
fine-tuning uses a lower learning rate for the backbone than for the classifier.
Training runs up to 20 epochs and stops based on validation macro accuracy;
validation loss history is retained to inspect overfitting. Checkpoints store
architecture, label order, seed, training history, validation temperature and
confidence threshold. Evaluation uses the deterministic per-class test split;
the test split is not used to fit calibration.

Training uses horizontal flips, small rotations, broad illumination and
contrast jitter, sensor-noise and blur augmentation, and random erasing as a
partial-occlusion proxy.
Inverse-frequency class weighting addresses the supplied tree's label-count
imbalance. Validation and test transforms do not apply random augmentation.

## Executable fixtures and independent oracle

`tests/test_project.py` checks deterministic/disjoint split behavior,
duplicate-ID rejection, geometry-preserving letterboxing and heatmap projection,
quality checks, abstention rules and metric calculations.
`tests/oracle.py` contains hand-specified expected center pixels for
label-preserving synthetic fixtures and is intentionally independent of the
corruption implementation. These tests are software correctness evidence, not
agronomic annotation or model-accuracy evidence.

## Metric definitions

- **Field-condition detection accuracy (proxy):** arithmetic mean of top-1
  accuracy across low-light, overexposed, blur, noise and occlusion synthetic
  slices; it is not a farm estimate.
- **Curated-versus-field gap (proxy):** clean curated test top-1 accuracy minus
  that synthetic-slice macro average, in percentage points.
- **Abstention correctness:** fraction of clean and predeclared critical-slice
  images whose accept/reject decision matches the protocol; clean slices expect
  accept and low-light, blur and occlusion slices expect abstention.
- **Critical-scene failure rate:** accepted misclassifications divided by all
  low-light, blur and occlusion proxy examples. Abstentions are not counted as
  accepted errors.

These are explicitly synthetic proxy metrics, not real field metrics. The
corruption operators are deterministic and preserve the source label for the
test oracle; that assumption is only appropriate for software fixtures.
Report each scene's accuracy, coverage, selective accuracy and abstention
correctness, not only the aggregate. Thresholds are empirically selected on validation data with a 90% minimum
confidence floor; they do not provide a formal risk guarantee or reliably
reject out-of-scope images.

## Expected artifacts

The evaluator generates:

- `artifacts/evaluation/<architecture>-report.json`: metric values, class list,
  split seed, device/resource profile, scene slices and scope disclaimer.
- `artifacts/evaluation/<architecture>-failure-log.csv`: accepted
  misclassifications with true/predicted class, confidence and scene.

Record the command, Python/PyTorch/torchvision versions, hardware, run date,
pretrained-weight status, full logs, and hashes of any frozen field manifest
alongside the results. Re-run both candidates with the same manifest.

## Field evidence still required

There are no independent farmer/farm photographs in the supplied workspace.
Before claiming field-condition accuracy or a measured lab-to-field gap:

1. Obtain permission and agree the capture protocol with growers and an
   agronomy reviewer.
2. Freeze an independent farm sample manifest and expert-adjudicated labels.
3. Capture normal, boundary and failure-mode scenes across farms, devices,
   lighting and backgrounds; record capture metadata.
4. Group by farm/plant/device before assigning a held-out evaluation split.
5. Freeze acceptance targets before looking at held-out outcomes.
6. Add field-only results and failure analysis without tuning on the test set.

**Gate 2 decision:** not demonstrated until both reference runs and an integrated
upload inference run are recorded. Independent farm validation remains a
separate prerequisite for any field-performance claim.
