import torch, tqdm
import numpy as np
from prettytable import PrettyTable
from pycocoeval import mask as mask_utils

RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"


def _extract_category_meta(dataset):
    categories = dataset.get('categories', [])
    cat_ids = [int(cat['id']) for cat in categories]
    class_names = [str(cat.get('name', cat['id'])) for cat in categories]
    id_to_idx = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}
    return cat_ids, class_names, id_to_idx


def _format_metric(value):
    if value is None:
        return 'N/A'
    return f'{value:.3f}'


def _build_overall_metric_row(p, r, f1, ap):
    if len(p) == 0:
        return ['all', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A']
    map75_col = 5 if ap.shape[1] > 5 else ap.shape[1] - 1
    return [
        'all',
        _format_metric(float(np.mean(p))),
        _format_metric(float(np.mean(r))),
        _format_metric(float(np.mean(f1))),
        _format_metric(float(np.mean(ap[:, 0]))),
        _format_metric(float(np.mean(ap[:, map75_col]))),
        _format_metric(float(np.mean(ap))),
    ]


def _build_class_metric_rows(class_names, ap_class, p, r, f1, ap):
    metrics_by_class = {}
    ap_class = np.asarray(ap_class, dtype=int) if len(ap_class) else np.array([], dtype=int)
    for i, class_idx in enumerate(ap_class.tolist()):
        map75_col = 5 if ap.shape[1] > 5 else ap.shape[1] - 1
        metrics_by_class[int(class_idx)] = {
            'precision': float(p[i]),
            'recall': float(r[i]),
            'f1': float(f1[i]),
            'map50': float(ap[i, 0]),
            'map75': float(ap[i, map75_col]),
            'map5095': float(np.mean(ap[i])),
        }

    rows = []
    for class_idx, class_name in enumerate(class_names):
        metric = metrics_by_class.get(class_idx)
        if metric is None:
            rows.append([class_name, 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A'])
            continue
        rows.append([
            class_name,
            _format_metric(metric['precision']),
            _format_metric(metric['recall']),
            _format_metric(metric['f1']),
            _format_metric(metric['map50']),
            _format_metric(metric['map75']),
            _format_metric(metric['map5095']),
        ])
    return rows


def _finalize_stats(stats):
    if len(stats) == 0:
        return None
    return [torch.cat(x, 0).cpu().numpy() for x in zip(*stats)]

def clip_boxes(boxes, shape):
    if isinstance(boxes, torch.Tensor):
        boxes[..., 0].clamp_(0, shape[1])
        boxes[..., 1].clamp_(0, shape[0])
        boxes[..., 2].clamp_(0, shape[1])
        boxes[..., 3].clamp_(0, shape[0])
    else:
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])

def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes

def box_iou(box1, box2, eps=1e-7):
    """
    Calculate intersection-over-union (IoU) of boxes. Both sets of boxes are expected to be in (x1, y1, x2, y2) format.
    Based on https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py

    Args:
        box1 (torch.Tensor): A tensor of shape (N, 4) representing N bounding boxes.
        box2 (torch.Tensor): A tensor of shape (M, 4) representing M bounding boxes.
        eps (float, optional): A small value to avoid division by zero. Defaults to 1e-7.

    Returns:
        (torch.Tensor): An NxM tensor containing the pairwise IoU values for every element in box1 and box2.
    """

    
    (a1, a2), (b1, b2) = box1.float().unsqueeze(1).chunk(2, 2), box2.float().unsqueeze(0).chunk(2, 2)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp_(0).prod(2)

    return inter / ((a2 - a1).prod(2) + (b2 - b1).prod(2) - inter + eps)

def mask_iou(mask1: torch.Tensor, mask2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    intersection = torch.matmul(mask1, mask2.T).clamp_(0)
    union = (mask1.sum(1)[:, None] + mask2.sum(1)[None]) - intersection
    return intersection / (union + eps)

def process_batch_det(detections, labels, iouv):
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=iouv.device)

def process_batch_mask(pred_masks, pred_cls, label_mask, label_cls, iouv):
    correct = np.zeros((pred_masks.shape[0], iouv.shape[0]), dtype=bool)
    iou = mask_iou(label_mask.flatten(1), pred_masks.flatten(1).float())
    correct_class = label_cls[:, np.newaxis] == pred_cls
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=iouv.device)

def smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode='valid')


def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    """ Compute the average precision, given the recall and precision curves.
    Source: https://github.com/rafaelpadilla/Object-Detection-Metrics.
    # Arguments
        tp:  True positives (nparray, nx1 or nx10).
        conf:  Objectness value from 0-1 (nparray).
        pred_cls:  Predicted object classes (nparray).
        target_cls:  True object classes (nparray).
        plot:  Plot precision-recall curve at mAP@0.5
        save_dir:  Plot save directory
    # Returns
        The average precision as computed in py-faster-rcnn.
    """

    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]

    px, py = np.linspace(0, 1, 1000), []
    ap, p, r = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        n_l = nt[ci]
        n_p = i.sum()
        if n_p == 0 or n_l == 0:
            continue

        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)

        recall = tpc / (n_l + eps)
        r[ci] = np.interp(-px, -conf[i], recall[:, 0], left=0)

        precision = tpc / (tpc + fpc)
        p[ci] = np.interp(-px, -conf[i], precision[:, 0], left=1)

        for j in range(tp.shape[1]):
            ap[ci, j], mpre, mrec = compute_ap(recall[:, j], precision[:, j])

    f1 = 2 * p * r / (p + r + eps)

    i = smooth(f1.mean(0), 0.1).argmax()
    p, r, f1 = p[:, i], r[:, i], f1[:, i]
    tp = (r * nt).round()
    fp = (tp / (p + eps) - tp).round()
    return tp, fp, p, r, f1, ap, unique_classes.astype(int)


def compute_ap(recall, precision):

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    method = 'interp'
    if method == 'interp':
        x = np.linspace(0, 1, 101)
        ap = np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, 'trapezoid') else np.trapz(np.interp(x, mrec, mpre), x)
    else:
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    return ap, mpre, mrec

class ConfusionMatrix:
    def __init__(self, nc, conf=0.25, iou_thres=0.45):
        self.matrix = np.zeros((nc + 1, nc + 1))
        self.nc = nc
        self.conf = conf
        self.iou_thres = iou_thres
        self.logger = None
    
    def set_logger(self, logger):
        self.logger = logger

    def process_batch(self, detections, labels):
        if detections is None:
            detections = np.zeros((0, 6))
        if labels is None:
            labels = np.zeros((0, 5))
            
        detections = detections[detections[:, 4] > self.conf]
        gt_classes = labels[:, 0].astype(int)
        detection_classes = detections[:, 5].astype(int)
        
        iou = self.box_iou(labels[:, 1:], detections[:, :4])
        
        x = np.where(iou > self.iou_thres)
        
        if x[0].shape[0]:
            matches = np.concatenate((np.stack(x, 1), iou[x[0], x[1]][:, None]), 1)
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        else:
            matches = np.zeros((0, 3))

        n = matches.shape[0] > 0
        m0, m1, _ = matches.transpose().astype(int)
        
        for i, gc in enumerate(gt_classes):
            j = m0 == i
            if n and sum(j) == 1:
                self.matrix[gc, detection_classes[m1[j]]] += 1
            else:
                self.matrix[gc, self.nc] += 1

        if n:
            for i, dc in enumerate(detection_classes):
                if not any(m1 == i):
                    self.matrix[self.nc, dc] += 1
        else:
            for dc in detection_classes:
                self.matrix[self.nc, dc] += 1

    def matrix_to_metrics(self):
        tp = np.diag(self.matrix)[:-1]
        fp = self.matrix[:-1, :-1].sum(1) - tp
        fn = self.matrix[:-1, :-1].sum(0) - tp
        
        precision = tp / (tp + fp + 1e-16)
        recall = tp / (tp + fn + 1e-16)
        f1 = 2 * precision * recall / (precision + recall + 1e-16)
        
        return precision, recall, f1

    def print(self):
        self.logger.info(RED + "------------------------ Confusion Matrix ------------------------" + RESET)
        for i in range(self.nc + 1):
            self.logger.info(' '.join(map(str, self.matrix[i])))

    def plot(self, save_dir='', names=None):
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            from pathlib import Path
            
            array = self.matrix / (self.matrix.sum(0).reshape(1, -1) + 1E-9)
            array[array < 0.005] = np.nan
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 9), tight_layout=True)
            nc, nn = self.nc, len(names) if names else self.nc + 1
            
            if names is None:
                names = [f'Class {i}' for i in range(nc)] + ['Background']
            
            sns.set(font_scale=1.0)
            labels = (0 < nn < 99) and (nn == nc + 1)
            ticklabels = names if labels else "auto"
            
            sns.heatmap(array,
                       ax=ax,
                       annot=nc < 30,
                       annot_kws={"size": 8},
                       cmap='rocket',
                       fmt='.2f',
                       square=True,
                       vmin=0.0,
                       xticklabels=ticklabels,
                       yticklabels=ticklabels).set_facecolor((1, 1, 1))
            
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title('Confusion Matrix (Normalized)')
            
            fig.savefig(save_dir / 'confusion_matrix.png', dpi=250)
            plt.close()
            self.logger.info(f"Confusion matrix saved to {save_dir / 'confusion_matrix.png'}")
        except Exception as e:
            self.logger.warning(f"Failed to plot confusion matrix: {e}")

    @staticmethod
    def box_iou(box1, box2):
        def box_area(box):
            return (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])

        area1 = box_area(box1)
        area2 = box_area(box2)

        inter = (np.minimum(box1[:, None, 2:], box2[:, 2:]) - 
                np.maximum(box1[:, None, :2], box2[:, :2])).clip(0).prod(2)
        
        return inter / (area1[:, None] + area2 - inter)

def get_yolo_det_metrice(logger, coco_evaluator, coco_pred_json, save_dir=None):
    logger.info(RED + "------------------------ YOLO Metrics[bbox] Start ------------------------" + RESET)
    logger.info(RED + "------------------------ YOLO指标和COCO指标有差异属于正常情况 ------------------------" + RESET)
    iouv = torch.linspace(0.5, 0.95, 10)
    niou = iouv.numel()
    stats = []

    cocoGt = coco_evaluator.coco_eval['bbox'].cocoGt

    _, class_names, id_to_idx = _extract_category_meta(cocoGt.dataset)

    image_ids = sorted(list(cocoGt.imgs.keys()))
    image_id_dict = {i: {'pred': [], 'label': []} for i in image_ids}

    for key in cocoGt.anns:
        data = cocoGt.anns[key]
        class_idx = id_to_idx.get(int(data['category_id']))
        if class_idx is None:
            continue
        x_min, y_min, w, h = data['bbox'][0], data['bbox'][1], data['bbox'][2], data['bbox'][3]
        x_max, y_max = x_min + w, y_min + h

        image_id_dict.setdefault(data['image_id'], {'pred': [], 'label': []})
        image_id_dict[data['image_id']]['label'].append(np.array([class_idx, x_min, y_min, x_max, y_max]))
    
    for data in coco_pred_json:
        score = data['score']
        class_idx = id_to_idx.get(int(data['category_id']))
        if class_idx is None:
            continue
        x_min, y_min, w, h = data['bbox'][0], data['bbox'][1], data['bbox'][2], data['bbox'][3]
        x_max, y_max = x_min + w, y_min + h

        if data['image_id'] not in image_id_dict:
            continue

        image_id_dict[data['image_id']]['pred'].append(np.array([x_min, y_min, x_max, y_max, float(score), class_idx]))
    
    confusion_matrix = ConfusionMatrix(nc=len(class_names), conf=0.25, iou_thres=0.5)
    confusion_matrix.set_logger(logger)
    for idx, image_id in enumerate(tqdm.tqdm(list(image_id_dict.keys()), desc="Cal YOLO(bbox) mAP...")):
        label = np.array(image_id_dict[image_id]['label'])
        pred = np.array(image_id_dict[image_id]['pred'])
        
        if len(pred) == 0:
            pred = np.empty((0, 6))
        else:
            pred = torch.from_numpy(pred[pred[:, 4].argsort()[::-1]])
        
        if len(label) == 0:
            label = np.empty((0, 5))
        
        nl, npr = label.shape[0], pred.shape[0]
        correct = torch.zeros(npr, niou, dtype=torch.bool)
        if npr == 0:
            if nl:
                stats.append((correct, *torch.zeros((2, 0)), torch.from_numpy(label[:, 0])))
            continue
        
        if nl:
            correct = process_batch_det(pred, torch.from_numpy(label), iouv)
        stats.append((correct, pred[:, 4], pred[:, 5], torch.from_numpy(label[:, 0])))

        if save_dir is not None:
            confusion_matrix.process_batch(pred.numpy(), label)

    finalized_stats = _finalize_stats(stats)
    if finalized_stats is None or finalized_stats[3].size == 0:
        p = np.array([])
        r = np.array([])
        f1 = np.array([])
        ap = np.zeros((0, 10))
        ap_class = np.array([], dtype=int)
    else:
        tp, fp, p, r, f1, ap, ap_class = ap_per_class(*finalized_stats)

    if save_dir is not None:
        confusion_matrix.plot(save_dir=save_dir, names=class_names + ['background'])

    table = PrettyTable()
    table.title = f"YOLO Metrics(bbox)"
    table.field_names = ["Classes", 'Precision', 'Recall', 'F1-Score', 'mAP50', 'mAP75', 'mAP50-95']
    table.add_row(_build_overall_metric_row(p, r, f1, ap))
    for row in _build_class_metric_rows(class_names, ap_class, p, r, f1, ap):
        table.add_row(row)
    print(table)

def get_yolo_seg_metrice(logger, coco_evaluator, coco_pred_json, save_vis=False, vis_dir='./yolo_mask_visualization'):
    logger.info(RED + "------------------------ YOLO Metrics[segm] Start ------------------------" + RESET)
    logger.info(RED + "------------------------ YOLO指标和COCO指标有差异属于正常情况 ------------------------" + RESET)
    iouv = torch.linspace(0.5, 0.95, 10)
    niou = iouv.numel()
    stats = []

    cocoGt = coco_evaluator.coco_gt['segm']

    _, class_names, id_to_idx = _extract_category_meta(cocoGt.dataset)
    
    image_size_dict = {}
    for data in cocoGt.imgs:
        image_size_dict[cocoGt.imgs[data]['id']] = (cocoGt.imgs[data]['height'], cocoGt.imgs[data]['width'])

    image_ids = sorted(list(cocoGt.imgs.keys()))
    image_id_dict = {i: {'pred_mask': [], 'pred_cls': [], 'pred_score': [], 'label_mask': [], 'label_cls': []} for i in image_ids}

    for key in cocoGt.anns:
        data = cocoGt.anns[key]
        class_idx = id_to_idx.get(int(data['category_id']))
        if class_idx is None:
            continue
        mask = mask_utils.decode(data['segmentation'])

        image_id_dict.setdefault(data['image_id'], {'pred_mask': [], 'pred_cls': [], 'pred_score': [], 'label_mask': [], 'label_cls': []})
        image_id_dict[data['image_id']]['label_cls'].append(class_idx)
        image_id_dict[data['image_id']]['label_mask'].append(mask)
    
    for data in coco_pred_json:
        score = data['score']
        class_idx = id_to_idx.get(int(data['category_id']))
        if class_idx is None:
            continue
        mask = mask_utils.decode(data['segmentation'])

        if data['image_id'] not in image_id_dict:
            continue

        image_id_dict[data['image_id']]['pred_score'].append(score)
        image_id_dict[data['image_id']]['pred_cls'].append(class_idx)
        image_id_dict[data['image_id']]['pred_mask'].append(mask)
    

    for idx, image_id in enumerate(tqdm.tqdm(list(image_id_dict.keys()), desc="Cal YOLO(segm) mAP...")):
        label_cls = np.array(image_id_dict[image_id]['label_cls'])
        label_mask = np.array(image_id_dict[image_id]['label_mask'])
        pred_conf = np.array(image_id_dict[image_id]['pred_score'])
        pred_cls = np.array(image_id_dict[image_id]['pred_cls'])
        pred_mask = np.array(image_id_dict[image_id]['pred_mask'])

            
            
            
            
            
            
            
        
        if len(pred_conf) == 0:
            pred_conf = np.empty((0, 1))
            pred_cls = np.empty((0, 1))
            pred_mask = np.empty((0, 1))
        else:
            pred_conf = torch.from_numpy(np.array(pred_conf))
            pred_cls = torch.from_numpy(np.array(pred_cls))
            pred_mask = torch.from_numpy(np.array(pred_mask))
        
        nl, npr = label_cls.shape[0], pred_conf.shape[0]
        correct = torch.zeros(npr, niou, dtype=torch.bool)
        if npr == 0:
            if nl:
                stats.append((correct, *torch.zeros((2, 0)), torch.from_numpy(label_cls)))
            continue
        
        if nl:
            correct = process_batch_mask(pred_mask.float(), pred_cls, torch.from_numpy(label_mask).float(), torch.from_numpy(label_cls), iouv)
        stats.append((correct, pred_conf, pred_cls, torch.from_numpy(label_cls)))

    finalized_stats = _finalize_stats(stats)
    if finalized_stats is None or finalized_stats[3].size == 0:
        p = np.array([])
        r = np.array([])
        f1 = np.array([])
        ap = np.zeros((0, 10))
        ap_class = np.array([], dtype=int)
    else:
        tp, fp, p, r, f1, ap, ap_class = ap_per_class(*finalized_stats)

    table = PrettyTable()
    table.title = f"YOLO Metrics(segm)"
    table.field_names = ["Classes", 'Precision', 'Recall', 'F1-Score', 'mAP50', 'mAP75', 'mAP50-95']
    table.add_row(_build_overall_metric_row(p, r, f1, ap))
    for row in _build_class_metric_rows(class_names, ap_class, p, r, f1, ap):
        table.add_row(row)
    print(table)