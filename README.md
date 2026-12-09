# READ: Evidence-aware allocation, refinement and decoding for tiny object detection in aerial images

READ reuses shallow image features across scale-aware evidence allocation (SERA), role- and conflict-aware evidence refinement (RCER), and geometry- and evidence-aware decoder readout (GEAR).

The release provides the READ implementation, training and inference entry points, and the VisDrone2019-DET configurations from the main comparison and the eight module combinations. The original full READ stage-2 checkpoint contains the EMA state used for the paper's results.

## Checkpoint

| Dataset | Configuration | AP | Tiny-AP | Weights |
| --- | --- | ---: | ---: | --- |
| VisDrone2019-DET validation | Full READ, 640 × 640 | 33.66 | 16.19 | [Stage-2 checkpoint](https://github.com/rs051202/READ-Tiny-Object-Detection/releases/download/v1.0.0/READ-VisDrone2019-DET-best-stg2.pth) |

Save the checkpoint in `weights/`. Its SHA-256 checksum is listed in the [release assets](https://github.com/rs051202/READ-Tiny-Object-Detection/releases/tag/v1.0.0).

## Installation

The experiments used Python 3.11 and PyTorch 2.4.1 on Linux. Install the matching torchvision 0.19.1 build for your PyTorch platform and CUDA version, then install the remaining dependencies. The COCO evaluator build requires a C compiler.

```bash
python -m pip install -r requirements.txt
python -m pip install ./pycocoeval
```

Run the following commands from the repository root.

## Image inference

```bash
python -m tools.infer path/to/image.jpg \
  --checkpoint weights/READ-VisDrone2019-DET-best-stg2.pth \
  --output predictions.json
```

This loads the EMA weights. Output boxes use original-image xyxy coordinates and zero-based VisDrone class indices. The score threshold applies to this standalone example.

## VisDrone preparation

Obtain the VisDrone2019-DET train and validation splits from the [dataset project](https://github.com/VisDrone/VisDrone-Dataset). Extract them in `data/VisDrone2019/` with their original split directory names, then convert the annotations to COCO format.

```bash
python tools/visdrone2coco.py data/VisDrone2019/VisDrone2019-DET-train \
  --output data/VisDrone2019/VisDrone2019-DET-train/annotations/train.json
python tools/visdrone2coco.py data/VisDrone2019/VisDrone2019-DET-val \
  --output data/VisDrone2019/VisDrone2019-DET-val/annotations/val.json
```

For training from initialization, HGNetv2-B2 uses the upstream D-FINE pretrained backbone. The loader can download it, or you can put [the pretrained backbone](https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B2_stage1.pth) under `weight/hgnetv2/`.

## Train and evaluate

```bash
python GEAR/train.py -c configs/test/visdrone_gear_full_20260802.yml --seed 0
python GEAR/train.py -c configs/test/visdrone_gear_full_20260802.yml \
  --resume weights/READ-VisDrone2019-DET-best-stg2.pth --test-only
```

The training configuration uses the paper's 120-epoch schedule. The evaluator uses original-image bounding-box areas, top-300 detections and an inclusive Tiny area range of [0, 256] square pixels. The provided AP values come from the original training-time EMA validation. The test-only path uses the implementation's deployment conversion.

## Acknowledgements

The detection engine is based on [DEIM](https://github.com/Intellindust-AI-Lab/DEIM), [D-FINE](https://github.com/Peterande/D-FINE) and [RT-DETR](https://github.com/lyuwenyu/RT-DETR). The modified evaluator is based on the [Microsoft COCO API](https://github.com/cocodataset/cocoapi). Upstream notices and licenses are included. The public code copy limits model registration to the families used for these configurations and replaces server dataset paths with relative paths.