# READ

Code for *READ: Evidence-aware allocation, refinement and decoding for tiny object detection in aerial images*.

## Checkpoint

Full READ on VisDrone2019-DET validation achieves **33.66 AP** and **16.19 Tiny-AP**. [Download weights](https://github.com/rs051202/READ-Tiny-Object-Detection/releases/tag/v1.0.0) and save the checkpoint in `weights/`.

## Quick start

Install Python 3.11, PyTorch 2.4.1 and torchvision 0.19.1. Then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt ./pycocoeval
python -m tools.infer path/to/image.jpg --checkpoint weights/READ-VisDrone2019-DET-best-stg2.pth
```

For training and evaluation, download [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), convert the annotations with `tools/visdrone2coco.py`, and set the paths in `configs/test/visdrone2019.yml`.

```bash
python GEAR/train.py -c configs/test/visdrone_gear_full_20260802.yml --seed 0
python GEAR/train.py -c configs/test/visdrone_gear_full_20260802.yml --test-only \
  --resume weights/READ-VisDrone2019-DET-best-stg2.pth
```

READ builds on [DEIM](https://github.com/Intellindust-AI-Lab/DEIM), [D-FINE](https://github.com/Peterande/D-FINE), [RT-DETR](https://github.com/lyuwenyu/RT-DETR) and the [Microsoft COCO API](https://github.com/cocodataset/cocoapi).
