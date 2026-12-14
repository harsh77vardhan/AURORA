# Phase 6.2 learning guide

## Classification and detection

A classifier answers an image-level question such as “does this photograph contain an eye?” A detector also answers “where is the target eye?” by predicting a bounding box. AURORA’s experiment asks for one target box because the intended input is a close-up of one eye. A full-face photo can contain eyes while leaving the intended target ambiguous. A closed eye can be present while providing insufficient visibility for the quality checker.

The experimental model predicts eye presence, whether there is a unique localizable target, and one box. This lets the quality checker hold an image when either the target or its visibility is uncertain.

## Boxes and intersection over union

AURORA uses half-open `[left, top, right, bottom]` pixel edges on the original photo after applying EXIF orientation. The origin is the top-left corner. A box `[10, 20, 50, 60]` is 40 pixels wide and 40 pixels tall. The right and bottom coordinates are exclusive and may equal the image width and height.

The model operates on an aspect-preserving resize with padding, called a letterbox. Before training, the target edges are mapped into the padded input and expressed as fractions of the model input size. At inference, the transform is inverted to recover oriented original-resolution coordinates. Using the correct padding and scale on both axes matters because the quality checker crops the original pixels.

Intersection over union (IoU) divides the area covered by both boxes by the area covered by either box. Identical boxes score 1 and disjoint boxes score 0. For a recall threshold of 0.50, count an eligible reference eye as localized only when the detector proposes a box whose IoU is at least 0.50. Include abstentions in the denominator and report the number of reference boxes. [TorchVision IoU reference](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html)

## Features, transfer learning, and training

A convolutional neural network (CNN) slides learnable filters over the input. Early layers respond to local patterns such as edges and texture. Later layers combine those patterns using information from wider areas. The MobileNetV3-Small feature extractor shares this computation across the presence, localizability, and box heads. [MobileNetV3 paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html)

Transfer learning starts with features trained for another task and adapts them to a new task. A future AURORA experiment could test whether a verified, appropriately licensed general-image checkpoint learns faster or works better than random initialization. A paired comparison should share the same data split, preprocessing, and evaluation. Freeze the feature extractor while the new heads learn, then compare limited fine-tuning if the data and compute budget support it. The synthetic Phase 6.2 checks start with random weights. [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

A training batch pairs images with known answers. The model makes a prediction for each image. Its class losses penalize incorrect presence and localizability predictions where labels are known. The box loss penalizes coordinate errors for images with an annotated target box. Backpropagation computes how model parameters influenced the losses, and the optimizer updates those parameters. A grouped validation set is used to inspect errors and choose thresholds. Hold out entire patient, duplicate and derivative groups to avoid evaluating on near copies of training images. [TorchVision detection tutorial on datasets, boxes, and masks](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html)

## Inference and the quality checker

Inference loads a verified local checkpoint, preprocesses the photo like a training input, and runs a forward pass with parameter updates disabled. The adapter can report `eye_detected` with a candidate box, `not_eye` when a reviewed research checkpoint meets the experimental absence threshold, `uncertain` when the evidence is ambiguous, or `unavailable` when the verified model cannot be used. Model scores need representative validation and calibration before they can support operating thresholds.

When the quality checker receives a valid box, it can measure blur, exposure, and framing on that region. A box supplies location. Region measurements and separate visibility evidence still determine whether enough detail is available. The experimental adapter never establishes visibility, so it cannot produce `ACCEPT`. A synthetic smoke test can show that these decisions work through the code paths. Real-image evaluation is needed to establish close-up localization performance. [Image quality design](../IMAGE_QUALITY_DESIGN.md)

## Three coding exercises

1. **Compute IoU by hand and in Python.** Write a function taking two `xyxy` tuples. For intersecting edges use the greater left and top coordinates and the smaller right and bottom coordinates. Clamp each intersection dimension at zero. Test identical boxes, disjoint boxes, and `(10, 10, 50, 50)` versus `(30, 30, 70, 70)`. The last answer is `1 / 7`. Compare your outputs with TorchVision.
2. **Map a box through letterboxing.** Start with an 800 × 400 image and a 200 × 200 model input. Resize uniformly by 0.25, then add 50 pixels of padding above and below the image. Map `[200, 100, 600, 300]` to the padded input, then divide by 200. Your normalized box should be `[0.25, 0.375, 0.75, 0.625]`. Write the inverse and confirm it recovers the original box.
3. **Practice abstention with scores.** Implement a toy policy that returns `not_eye` for a presence score at most 0.1 and a localizability score below 0.9, `eye_detected` when presence and localizability both reach 0.9 and the box is valid, and `uncertain` otherwise. Try `(0.05, 0.05)`, `(0.95, 0.20)`, and `(0.95, 0.95)` with a valid box. Expect one negative, one abstention, and one candidate box. An unexpected pairing such as `(0.05, 0.95)` should also abstain. Change the box to `[20, 20, 10, 10]` and confirm the third case abstains. These exercise thresholds are made-up values. The shipped adapter also withholds `not_eye` for synthetic checkpoints. Keep a candidate separate from the checker’s visibility decision.
