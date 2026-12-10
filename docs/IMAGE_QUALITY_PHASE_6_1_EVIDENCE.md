# Phase 6.1 representative checks and CPU benchmark

## Representative image checks

The feasibility collection contains five authentic public photographs and twelve
synthetic fixtures. It uses a smartphone photograph, a macro photograph with a
different iris appearance, a closed eye photographed from above, a full-face
portrait and a non-eye photograph. Photograph derivatives stay in the same
source group as their original. The two photographs from Rapidreflex can share
a subject and should stay together in any later source-grouped split.

| Local file | Source and rights | Original dimensions | Verified SHA-256 |
| --- | --- | ---: | --- |
| phone-eye.jpg | Kookaaa, [Close up shot of the human eye, 9 August 2024](https://commons.wikimedia.org/wiki/File:Close_up_shot_of_the_human_eye,_9_August_2024.jpg), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 1463×1269 | `9e310ecd30a4ca7d18310944b2c36ae61d51ac77b04c7ec198cca10381fb7856` |
| macro-eye.jpg | Rapidreflex, [Human eye close up, anterior view](https://commons.wikimedia.org/wiki/File:Human_eye_close_up,_anterior_view.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 1785×1785 | `60d4a05ae793f1fdc7843096e64caf518f4fa27b4eec0e3a683c3e287c442511` |
| closed-eye.jpg | Rapidreflex, [Closed human eye, superior view](https://commons.wikimedia.org/wiki/File:Closed_human_eye,_superior_view.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 2060×1545 | `9343a56f5faa889c82f39f59a16d198a234b74c0508287833b1058b4770c20a9` |
| astronaut.png | NASA portrait of Eileen Collins, [scikit-image release asset](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), public domain per scikit-image | 512×512 | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| coffee.png | Rachel Michetti, [scikit-image release asset](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee), CC0 | 600×400 | `cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7` |

The benchmark verifies the JPEGs against the Commons-published SHA-1 and the
PNGs against the [scikit-image v0.25.2 data registry](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_registry.py).
The originals remain unmodified. The script saves synthetic variants in a
temporary directory and adds a 4032×3024 resampled JPEG solely to measure the
cost of decoding and processing a 12 MP file. Synthetic occlusion, highlights,
defocus and motion simulate particular pixel changes. Field examples would be
needed to estimate how those artifacts behave on actual camera captures.

The reference rubric is an engineering judgment for single, open, adequately
framed eye capture. It has three eligible fixtures, ten retake fixtures, and
four reject fixtures. A full face calls for reframing even if eyes are present.
A false accept is an `ACCEPT` on a retake or reject fixture. A false reject is
an explicit `REJECT` on an eligible fixture. Eligible fixtures held by any
other outcome are also counted separately. `UNCERTAIN` counts as abstention.
The run used the checked-in thresholds on a development collection. Threshold
calibration and independent external evaluation remain future work.

| Gate mode | Accept | Retake | Reject | Abstain | False accept | False reject | Eligible held | Reference retakes returned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default (no detector) | 0 | 0 | 2 | 15 | 0/14 | 0/3 | 3/3 | 0/10 |
| Experimental OpenCV cascade | 0 | 1 | 2 | 14 | 0/14 | 0/3 | 3/3 | 1/10 |

| Fixture | Experimental gate | Detector result or visible quality finding |
| --- | --- | --- |
| Clear smartphone close-up | Uncertain | No usable proposal |
| Clear macro close-up | Uncertain | Present proposal around upper-right eyelashes, missing the pupil and central iris |
| Closed eye, superior view | Uncertain | Present proposal over closed lid and lashes |
| Full face | Uncertain | No unique eye proposal |
| Sharp coffee photograph | Uncertain | No usable proposal |
| Moderately blurred and dim derivative | Uncertain | No usable proposal |
| Low-resolution derivative, 128×111 | Retake | Eye proposal and low-resolution flag |
| Gaussian defocus derivative | Uncertain | Possible blur flag |
| Horizontal motion smear derivative | Uncertain | No blur flag at the default Laplacian threshold |
| Dark derivative | Uncertain | Dark and low-contrast flags |
| Overexposed derivative | Uncertain | Bright flag |
| Partial eye crop | Uncertain | No usable proposal |
| Simulated obstruction | Uncertain | No usable proposal |
| Simulated glare | Uncertain | No usable proposal |
| Sharp synthetic checkerboard | Uncertain | No usable proposal |
| Unsupported GIF | Reject | Input validation |
| Invalid JPEG | Reject | Input validation |

Visual inspection found zero usable localizations in the two clear authentic
close-ups. The macro candidate was [1349, 348, 1601, 600] in the EXIF-oriented
1785×1785 image. The closed-eye example returned [44, 531, 878, 1364]
in the 2060×1545 image. An eye proposal can therefore correspond to lashes
or closed-lid texture. Both sharp non-eye images abstained, with no proposals
or explicit non-eye rejections. Those observations support retaining the
cascade as an opt-in localization experiment that leaves visibility unknown.

The intentionally blurred defocus derivative had a Laplacian variance of 2.06.
The 25-pixel horizontal smear had a variance of 199.80 and escaped the
35-point threshold. Regional glare and blur measurements depend on having
a candidate crop and the glare and obstruction fixtures yielded none. Their
behavior cannot establish glare or obstruction sensitivity. The sample's size
and source coverage preclude subgroup performance or field error estimates.

## CPU benchmarking

The timer uses the wall clock from `time.perf_counter()`. Cold samples launch
a fresh interpreter and initialize the cascade before the first assessment.
The initialization times include OpenCV import, one-thread setup and checksum
verification. The subprocess wall times also include Python startup and
module imports. Files can be in the operating system page cache. Warm
samples reuse a loaded detector and give each stage one untimed call before
20 timed calls per file. P95 uses the nearest rank and equals the maximum
when there are five samples. Decoding includes local file I/O, verification,
and EXIF normalization. Detector inference includes grayscale resize and
coordinate mapping. The end-to-end stages include all applicable checks and
eye-region metrics. RSS is the highest process-wide resident memory
measured on the five fresh workers per input and includes runtime imports.

Measured on an AMD Ryzen 5 40 with Radeon Graphics (four cores, eight logical
CPUs), CachyOS Linux 7.3.7-2-cachyos x86-64, and Python 3.14.10. OpenCV 4.13.0
came from `opencv-python-headless==4.13.0.92`. OpenCV, OpenBLAS and OpenMP
used one thread each. The benchmark ran on CPU and used the checked-in
`configs/quality_config.yaml`.

| Installed component | Version | Installed bytes |
| --- | --- | ---: |
| numpy | 2.5.5 | 52,454,000 |
| Pillow | 13.0.0 | 3,983,295 |
| PyYAML | 6.0.4 | 882,372 |
| opencv-python-headless | 4.13.0.92 | 164,127,043 |
| OpenCV eye cascade XML | OpenCV 4.12.0 asset | 341,406 |

Installed package sizes sum files recorded by the package metadata and
exclude other packages. The XML is approximately 0.33 MiB. The headless
OpenCV runtime is approximately 156.5 MiB on this Linux installation.

### Warm stage timings

Values are median / P95 in milliseconds, with 20 timed calls per stage and
input. The macro case exercises the candidate-crop measurement path.

| Image | Dimensions | Encoded bytes | Decode | Whole-image quality | Detector inference | Default end to end | With detector end to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full face | 512×512 | 791,555 | 4.44 / 4.60 | 5.14 / 5.36 | 131.30 / 140.04 | 13.23 / 13.71 | 141.31 / 148.01 |
| Smartphone close-up | 1463×1269 | 478,950 | 11.88 / 13.24 | 14.96 / 17.67 | 126.11 / 131.12 | 25.56 / 28.76 | 150.87 / 154.69 |
| Macro close-up | 1785×1785 | 1,441,294 | 35.90 / 40.83 | 19.23 / 20.59 | 125.37 / 127.73 | 55.91 / 81.34 | 182.00 / 183.34 |
| Synthetic 12 MP | 4032×3024 | 1,614,576 | 63.36 / 66.06 | 25.02 / 26.32 | 119.15 / 122.44 | 91.24 / 95.26 | 219.69 / 228.45 |

### Cold worker timings and peak memory

Values are median / P95 in milliseconds with five fresh processes per input.
Peak RSS is the maximum among the five workers.

| Image | Detector initialization | First assessment | Subprocess wall time | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Full face | 21.67 / 22.23 | 172.24 / 174.49 | 392.96 / 410.47 | 133.8 |
| Smartphone close-up | 22.12 / 23.23 | 185.78 / 199.36 | 423.42 / 441.06 | 144.8 |
| Macro close-up | 21.74 / 24.21 | 222.04 / 233.47 | 456.64 / 473.29 | 158.9 |
| Synthetic 12 MP | 23.11 / 25.00 | 267.18 / 278.63 | 519.42 / 559.57 | 221.0 |

Detector inference was the largest measured stage on all four files.
Decoding took 63.36 ms median at 12 MP, and the full cold worker reached
221.0 MiB peak RSS. The 12 MP fixture is a resampled JPEG from the same
smartphone eye photograph and tests processing cost. Actual phone runtime
and memory use remain unmeasured.

## Reproduce the measurements

Acquire the five original files in a local scratch directory outside the
repository. The individual commands below use the exact source bytes.

~~~bash
fixtures=$(mktemp -d)
curl -fL -o "$fixtures/phone-eye.jpg" 'https://upload.wikimedia.org/wikipedia/commons/9/97/Close_up_shot_of_the_human_eye%2C_9_August_2024.jpg'
curl -fL -o "$fixtures/macro-eye.jpg" 'https://upload.wikimedia.org/wikipedia/commons/c/ce/Human_eye_close_up%2C_anterior_view.jpg'
curl -fL -o "$fixtures/closed-eye.jpg" 'https://upload.wikimedia.org/wikipedia/commons/9/9d/Closed_human_eye%2C_superior_view.jpg'
curl -fL -o "$fixtures/astronaut.png" 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png'
curl -fL -o "$fixtures/coffee.png" 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/coffee.png'
~~~

Acquire the local XML and an OpenCV 4.x runtime following the
[detector research notes](IMAGE_QUALITY_RESEARCH.md). Run from the repository
root after installing AURORA in the active environment. Only the separate
asset acquisition step uses the network. The JSON output contains input
checksums, per-case flags and metrics, dependency versions and sizes, timings,
and aggregate counts.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/benchmark_image_quality.py \
    --fixture-dir "$fixtures" \
    --model /path/to/haarcascade_eye.xml \
    --repeats 20 --cold-repeats 5 > /tmp/aurora-quality-benchmark.json
~~~
