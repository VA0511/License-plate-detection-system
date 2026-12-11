# Roboflow dataset source

- Dataset: Car_Numbers, version `dataset`
- Project: `vu-anh-jmpr8/car_numbers-itawn-ugt8u`
- Source: https://app.roboflow.com/vu-anh-jmpr8/car_numbers-itawn-ugt8u/dataset
- Export format: YOLOv8 object detection
- Exported: 2026-12-10
- License stated in the supplied `data.yaml`: CC BY 4.0
- Contents: 5,001 images; 3,553 train, 1,012 validation, 508 test; one class (`Car-n`)

The project-level `data.yaml` uses the single class name `plate` while preserving the original class ID and bounding boxes. This is a name normalization only. The supplied archive also contained split-local Roboflow YAML copies; this root-level file has paths matching the extracted directory structure.

This is a plate-localization dataset, not an OCR transcription dataset and not a vehicle-classification dataset. It contains a mixture of plate imagery, including non-Vietnamese plate examples, so evaluate it against held-out Vietnamese traffic-camera footage and add representative local images before treating its metrics as Vietnamese-system performance.

Attribution: Roboflow, Car_Numbers dataset, CC BY 4.0. Retain this attribution if redistributing the dataset or derivatives.
