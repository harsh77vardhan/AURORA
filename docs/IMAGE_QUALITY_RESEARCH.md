# Research notes and candidate approaches

This implementation is a deterministic foundation, not a trained neural network.

1. Classical focus and exposure metrics: a discrete Laplacian variance is inexpensive but sensitive to texture, noise, image size, sharpening and pathology. See Pertuz et al., Analysis of focus measure operators for shape-from-focus, Pattern Recognition (2013), DOI: 10.1016/j.patcog.2012.11.011. This is general focus research, not clinical validation.
2. Learned model: MobileNetV3 (Howard et al., Searching for MobileNetV3, 2019, https://arxiv.org/abs/1905.02244) is a candidate efficient backbone for transfer learning. ImageNet weights do not establish eye visibility or quality. Verify weight provenance and terms before selecting a checkpoint.
3. Hybrid: use bounded decoding, measurable quality hints and a separately validated detector/visibility model. This is the recommended experimental architecture for AURORA. No actual learned detector is bundled.

Candidate detector investigations: OpenCV cascade detection (https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) and MediaPipe Face Landmarker (https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker). Full-face assumptions may fail on close-up single-eye captures; do not enable these as eligibility gates without representative testing. OpenCV and MediaPipe source code are distributed under Apache-2.0 in current upstream repositories; specific model assets and redistribution terms require separate verification before use. No external model files or code are imported here.

Pillow and NumPy are existing project dependencies. Their standard licenses are permissive; this change adds no external assets. Research and licensing review is preliminary; no clinical operating point, detector performance or latency has been established.
