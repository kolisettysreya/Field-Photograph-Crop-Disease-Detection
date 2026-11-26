# Field Capture and Annotation Checklist

The supplied dataset contains no field-provenance metadata or lesion boxes.
Complete this protocol with the growers and an agronomy reviewer before
collecting evaluation samples.

## Capture

- Photograph tomato leaves on the plant where possible; include realistic
  background, other foliage and normal field lighting.
- Capture both normal scenes and predeclared boundary/failure scenes: shadow,
  glare, blur, partial occlusion, distance, clutter and low light.
- Preserve the original image, orientation metadata, pixel dimensions and a
  unique sample ID. Do not crop or enhance the frozen evaluation originals.
- Record consent, date, site/farm, plant identifier, device model, capture
  condition and operator where permitted. Do not publish identifying metadata
  without consent.
- Use a separate retake/failure label for unreadable images; do not force a
  disease label onto an unidentifiable image.

## Annotation

- Assign the approved crop/disease label using a written label guide and expert
  review. The ten supplied folder labels are provisional until approved.
- Have two annotators independently label a representative subset; adjudicate
  disagreements and report agreement before freezing the test manifest.
- Record symptom visibility, severity/ambiguity, background/occlusion and
  image-quality flags separately from the disease label.
- If localization is required, annotate each visible lesion as a rectangle in
  original-image pixel coordinates `(x_min, y_min, x_max, y_max)`. Check
  `0 <= x_min < x_max <= image_width` and
  `0 <= y_min < y_max <= image_height` after EXIF orientation is applied.
- Save original dimensions and a geometry-transform manifest for every derived
  image. Validate that boxes transform with the same scale, padding and crop as
  the image; round-trip a sample overlay against the original before training.
- Grad-CAM is not an annotation source and is not ground truth.

## Split and freeze checks

- Keep all images from the same plant together; also group by farm/site and
  device when those identifiers could leak capture-specific patterns.
- Deduplicate exact and near-duplicate images before splitting.
- Freeze train, calibration/validation and held-out test manifests before
  model selection. Keep the final farm/site/device test groups inaccessible to
  threshold tuning.
- Report sample counts, class balance, scene balance, excluded samples,
  annotator disagreements and the manifest hash.
