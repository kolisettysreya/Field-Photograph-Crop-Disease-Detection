# CP1 Gate 1: Problem, Scope, Evidence and Acceptance Contract

**Status: draft; approval evidence is outstanding.** This contract records the
implemented boundary and the decisions that still need the project supervisor,
an agronomy stakeholder, and, for field validation, independent sample
providers.

## Problem and system boundary

Screen a smartphone photograph of a tomato leaf for one of the ten supplied
dataset labels and return either a cautious class candidate or **Unsure**.
The system includes input-quality checks, classification, confidence-based
abstention, a Grad-CAM visualization, and offline evaluation scripts. It does
not identify other crops, confirm a pathogen, prescribe pesticides, estimate
yield loss, or establish that a highlighted activation is a lesion.

The attached paper says nine tomato classes; inspection found ten class
directories. The implementation uses all ten supplied labels pending approval
of that discrepancy. The available colour tree has 18,160 images; grayscale
and segmented trees contain matching derived views and are excluded from
training and test splits. No independent farm photographs, acquisition
metadata, stakeholder interview, expert labels, or localization annotations
were present in the workspace at implementation time.

## Source-to-claim map

| Source | Claim or requirement | What this implementation can substantiate |
|---|---|---|
| Attached paper, abstract and introduction | Field photos vary in lighting, background and camera quality; classifier should be able to abstain | Quality heuristics, synthetic stress slices and selective prediction are implemented; synthetic results do not establish farm performance |
| Attached paper, Sections II.C-E | Corruption augmentation, compact networks, uncertainty calibration and selective prediction are relevant approaches | PyTorch MobileNetV3-Small / EfficientNet-B0 candidates, training augmentation, validation temperature scaling and confidence/margin/quality abstention are implemented |
| Attached paper, contribution 1 | Tomato disease labels | Workspace contains ten labels, not the paper's nine; scope discrepancy requires stakeholder sign-off |
| Attached paper, contribution 4 | Independent farm samples stratified as normal, boundary and failure modes | No such samples were supplied; Gate 2 cannot claim this evidence yet |
| Workspace `tomato/colour` | Curated labelled image evidence | 18,160 images across ten folder labels; provenance is not asserted beyond the supplied folder structure |
| Workspace `tomato/grayscale`, `tomato/segmented` | Derived image variants | 18,160 images each; treated as related views, never as independent examples |

The supplied paper's bibliography and empirical statements have not been
independently verified by this implementation.

## Stakeholders and reproduction evidence

| Evidence | Status | Required next action |
|---|---|---|
| Intended beneficiary | Smallholder tomato grower, as described in the paper | Confirm language, device constraints, photo workflow and usefulness with growers |
| Domain reviewer | Not supplied | Name an agronomist/plant pathologist to review class scope, labels, capture checks and abstention wording |
| Supervisor / gate owner | Not supplied | Record named approval and date against this contract |
| Reproduction evidence | Dataset tree inspected; source-to-claim map and deterministic scripts provided | Run both reference models, retain exact commands/environment/reports, and independently reproduce key metrics |
| Independent farm evidence | Not supplied | Collect consented, provenance-labelled photos with expert adjudication, group by plant/site/device, and hold out farms/devices |

## Requirements and acceptance rules

| ID | Requirement | Acceptance evidence |
|---|---|---|
| R1 | Classify only the approved tomato label set | Checkpoint label list and ten-class test report match the approved contract |
| R2 | Never silently force a class on a flagged or ambiguous photo | Unit tests cover low image quality, low confidence and small top-two margin; app visibly returns Unsure |
| R3 | Keep derived image variants and related IDs out of cross-split leakage | Only canonical colour images are discovered; deterministic per-class split asserts unique IDs |
| R4 | Preserve image geometry for screening and visualization | Square letterbox preprocessing and heatmap projection tests preserve aspect ratio and original image dimensions |
| R5 | Compare at least two feasible model references under the same split | Train/evaluate MobileNetV3-Small and EfficientNet-B0 with the same seed; archive both reports and resource profiles |
| R6 | Quantify curated-to-field robustness honestly | Report clean versus synthetic-slice metrics separately; report real field values only after an independent field set is frozen |
| R7 | Do not imply lesion boxes from classification heatmaps | UI labels Grad-CAM as unvalidated and never returns a lesion box; real localization requires expert boxes and a localization metric |
| R8 | Make capture advice and known limitations clear | Capture/annotation guide, visible retake advice, and non-diagnostic app disclaimer |
| R9 | Keep model training/evaluation reproducible | Fixed seed, recorded architecture/class order/split, checkpoint metadata and generated evaluation JSON |

Before any real-world acceptance target is set, the stakeholders must define
minimum field-condition accuracy, minimum useful coverage, maximum accepted
critical-scene error, and maximum tolerable false-abstention rate. The attached
paper provides no numeric thresholds, so none are fabricated here.

## Architecture decision record

**ADR-1 (provisional):** use PyTorch/torchvision and compare MobileNetV3-Small
against EfficientNet-B0; serve the selected checkpoint with a local Streamlit
interface. Both candidates accept the same 224-pixel RGB input, training
splits, augmentation, calibration, evaluation slices and abstention policy.
The selected candidate is not frozen until measured accuracy, selective risk,
coverage, latency and checkpoint size are compared in the Gate 2 report.

MobileNetV3-Small is the first runnable reference because the paper emphasizes
low-cost/mobile deployment; EfficientNet-B0 supplies a second compact
transfer-learning-capable comparison. Weight downloads are opt-in. The initial
training mode starts from torchvision architecture initialization so training
does not silently depend on network access. Streamlit is a local demonstration,
not a production mobile application.

On the installed torchvision version, the ten-class heads contain 1,528,106
MobileNetV3-Small parameters and 4,020,358 EfficientNet-B0 parameters. These
are architecture counts, not measured latency, accuracy, RAM, or on-device
performance.

## Risk register

| Risk | Severity | Mitigation / evidence |
|---|---|---|
| Curated-image accuracy is mistaken for field accuracy | Critical | Reports label synthetic proxies explicitly; independent farm set is required before field claims |
| Wrong confident class prompts harmful treatment | Critical | Quality, confidence and margin abstention; no treatment advice; tune thresholds with an agronomy reviewer |
| Dataset labels or plant identity may be wrong | High | Audit and adjudicate a stratified sample; record reviewer and disagreement |
| Same plant/site/device leaks across evaluation | High | Obtain plant/site/device IDs for field data and group splits; current curated UUID split cannot establish plant independence |
| Synthetic transform does not represent actual capture distribution | High | Report each deterministic slice separately; do not equate it with field validation |
| Class-activation map is presented as lesion localization | High | UI and docs explicitly disclaim lesion-mask validity; collect lesion boxes and validate localization before claiming localization |
| Unequal per-class counts bias aggregate accuracy | Medium | Report per-class counts and macro metrics in the field evaluation extension |
| Confidence is miscalibrated or abstention leaves no useful coverage | High | Temperature scaling and empirical threshold on validation data; report coverage and selective accuracy, with no formal guarantee |
| User image privacy or network exposure | Medium | Local app inference; do not upload images or add telemetry without explicit consent and review |

## Capture and annotation checks

Use the capture guide before collection. Each field sample must have a unique
sample ID, source/site/plant/device and date metadata where consent permits,
crop and expert-adjudicated class, scene slice, capture-quality flags, and
annotator/reviewer. Store any lesion rectangles in original-image pixel
coordinates and record the image dimensions; never infer lesion boxes from
Grad-CAM. Keep farms/devices/plants grouped when splitting. Reject unreadable
files and resolve contradictory labels before the evaluation set is frozen.

## Gate 1 decision

**Not approved.** The software boundary and provisional engineering contract
are written, but stakeholder validation, numeric acceptance thresholds,
independent sample access, expert review, and signed scope approval remain
outstanding.
