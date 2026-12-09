# Modified for the READ release.
"""     
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)     
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.    
"""

 
import os, sys
import math    
import json
import gc  
import numpy as np   
from typing import Iterable     
from tqdm import tqdm 
from tidecv import TIDE, datasets

import torch 
import torch.amp   
from torch.utils.tensorboard import SummaryWriter 
from torch.cuda.amp.grad_scaler import GradScaler
     
from ..optim import ModelEMA, Warmup    
from ..data import CocoEvaluator
from ..misc import MetricLogger, MetricLogger_progress, SmoothedValue, dist_utils, plot_sample
from ..misc.modality_utils import normalize_tensor_minmax_per_sample
from ..logger_module import get_logger 
from ..extre_module.ops import Profile
from ..extre_module.utils import TQDM, RANK   
from ..deim.utils import coco_evaluator_per_class
from .sample_adapter import ( 
    move_samples_to_device,
    select_model_input_for_model,
    select_plot_samples_for_logging,  
)

from pycocoeval.yoloeval import get_yolo_det_metrice, get_yolo_seg_metrice    

CLEAR_MEMORY_STEP = 100     
TIME_DEBUG = False     
RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"  
logger = get_logger(__name__)


def _plot_training_modalities(samples, targets, data_loader, output_dir, epoch):     
    modality_samples = select_plot_samples_for_logging(samples, keys=("rgb", "npy"))
    is_multimodal_plot = len(modality_samples) > 1

    for modality, plot_samples in modality_samples: 
        if modality == "npy":     
            plot_samples = normalize_tensor_minmax_per_sample(plot_samples)   
        if modality == "rgb" and not is_multimodal_plot:
            suffix = ""  
        else: 
            suffix = f"_{modality}"    
        save_path = output_dir / f"train_batch_{epoch}{suffix}.png"     
        if data_loader.dataset.remap_mscoco_category:  
            plot_sample((plot_samples, targets), data_loader.dataset.category2name, save_path, data_loader.dataset.label2category)
        else:
            plot_sample((plot_samples, targets), data_loader.dataset.category2name, save_path)
    
def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()

    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)
    ema: ModelEMA = kwargs.get('ema', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)
    plot_train_batch_freq = kwargs.get('plot_train_batch_freq', 12)  
    output_dir = kwargs.get('output_dir', None)
    epoches = kwargs.get('epoches', -1)
    verbose_type = kwargs.get('verbose_type', 'origin')
    header = 'Epoch: {}/{}'.format(epoch, epoches)

    cur_iters = epoch * len(data_loader)
     
    if verbose_type == 'origin':  
        metric_logger = MetricLogger(delimiter="  ")
    else:  
        metric_logger = MetricLogger_progress(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    pbar = enumerate(metric_logger.log_every(data_loader, print_freq if verbose_type == 'origin' else 1, header))   
    
    dt = [
        Profile(device=device), 
        Profile(device=device), 
        Profile(device=device),
        Profile(device=device), 
        Profile(device=device)   
    ]   
  
    for i, (samples, targets) in pbar:
        if i % CLEAR_MEMORY_STEP == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()     

        if epoch % plot_train_batch_freq == 0 and i == 0:
            _plot_training_modalities(samples, targets, data_loader, output_dir, epoch)   
        with dt[0]:     
            samples = move_samples_to_device(samples, device, non_blocking=True)
            model_inputs = select_model_input_for_model(samples, model=model, key='rgb') 
            targets = move_samples_to_device(targets, device, non_blocking=True)
    
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

        if scaler is not None:
            with dt[1]:
                with torch.autocast(device_type=str(device), cache_enabled=True):
                    outputs = model(model_inputs, targets=targets)
            
            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():     
                logger.warning(outputs['pred_boxes'])    
                state = model.state_dict() 
                new_state = {} 
                for key, value in model.state_dict().items():
                    new_key = key.replace('module.', '')
                    state[new_key] = value
                new_state['model'] = state    
                dist_utils.save_on_master(new_state, "./NaN.pth")
            
            with dt[2]: 
                with torch.autocast(device_type=str(device), enabled=False):
                    loss_dict = criterion(outputs, targets, **metas)   
                loss = sum(loss_dict.values())
            
            with dt[3]:
                scaler.scale(loss).backward()
  
                if max_norm > 0:  
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)     
   
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
 
        else:
            with dt[1]:
                outputs = model(model_inputs, targets=targets)
            with dt[2]:
                loss_dict = criterion(outputs, targets, **metas)
                loss: torch.Tensor = sum(loss_dict.values())
            with dt[3]:  
                optimizer.zero_grad()
                loss.backward()
                
                if max_norm > 0: 
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)     
                optimizer.step()
  
        with dt[4]:
            if ema is not None:  
                ema.update(model) 
    
            if self_lr_scheduler:   
                optimizer = lr_scheduler.step(cur_iters + i, optimizer) 
            else:
                if lr_warmup_scheduler is not None:
                    lr_warmup_scheduler.step()     
     
            loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
            loss_value = sum(loss_dict_reduced.values())
            if not math.isfinite(loss_value):
                logger.warning("Loss is {}, stopping training".format(loss_value))
                logger.info(loss_dict_reduced)
                sys.exit(1)

            metric_logger.update(loss=loss_value, **loss_dict_reduced)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
     
            if writer and dist_utils.is_main_process() and global_step % 10 == 0:
                writer.add_scalar('Loss/total', loss_value.item(), global_step)
                for j, pg in enumerate(optimizer.param_groups):
                    writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)     
                for k, v in loss_dict_reduced.items():     
                    writer.add_scalar(f'Loss/{k}', v.item(), global_step)   

    metric_logger.synchronize_between_processes() 
    logger.info(f'Averaged stats:{metric_logger}')
    if TIME_DEBUG:
        time_data = [x.t / len(data_loader) for x in dt]
        logger.debug(RED + f"Data_to_Device:{time_data[0]:.6f}s Inference:{time_data[1]:.6f}s Loss:{time_data[2]:.6f}s Weight_Update:{time_data[3]:.6f}s" + RESET) 
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
   
    
@torch.no_grad() 
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device, test_only=False, output_dir=None, yolo_metrice=False, other_platform_model=None):
    if model is not None:   
        model.eval()    
    criterion.eval()
    coco_evaluator.cleanup()
   
    metric_logger = MetricLogger_progress(delimiter="  ")  
    header = 'Test:'
     
    iou_types = coco_evaluator.iou_types

    dt = [    
        Profile(device=device), 
        Profile(device=device)
    ] 
 
    coco_det_pred_json, coco_seg_pred_json = [], []
    for samples, targets in metric_logger.log_every(data_loader, 1, header):
        samples = move_samples_to_device(samples, device, non_blocking=True)
        model_inputs = select_model_input_for_model(samples, model=model, key='rgb')     
        targets = move_samples_to_device(targets, device, non_blocking=True)

        if model is not None:  
            with dt[0]:
                outputs = model(model_inputs)

            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

            with dt[1]:     
                results = postprocessor(outputs, orig_target_sizes, for_eval=True)
        else:
            if 'onnx' in other_platform_model: 
                with dt[0]: 
                    orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
                    onnx_result = other_platform_model['onnx'].run(    
                        output_names=None,
                        input_feed={'images': model_inputs.cpu().detach().numpy(), "orig_target_sizes": orig_target_sizes.cpu().detach().numpy()}
                    )

                    results = []  
                    if len(onnx_result) == 3:
                        labels, boxes, scores = onnx_result
                        for lab, box, sco in zip(labels, boxes, scores):
                            result = dict(labels=torch.from_numpy(lab), boxes=torch.from_numpy(box), scores=torch.from_numpy(sco))     
                            results.append(result)
                    elif len(onnx_result) == 4:
                        labels, boxes, scores, masks = onnx_result
                        for lab, box, sco, mask in zip(labels, boxes, scores, masks):
                            result = dict(labels=torch.from_numpy(lab), boxes=torch.from_numpy(box), scores=torch.from_numpy(sco), masks=torch.from_numpy(mask))  
                            results.append(result)   
   
            elif 'engine' in other_platform_model:
                with dt[0]:   
                    orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
                    output = other_platform_model['engine']({'images': model_inputs,     
                                                             'orig_target_sizes': orig_target_sizes.to(device)})
                    labels, boxes, scores, masks = output['labels'], output['boxes'], output['scores'], output.get('masks', None)    
 
                    results = []
                    if masks is None:
                        for lab, box, sco in zip(labels, boxes, scores):     
                            result = dict(labels=lab, boxes=box, scores=sco)
                            results.append(result)     
                    else:     
                        for lab, box, sco, mask in zip(labels, boxes, scores, masks):
                            result = dict(labels=lab, boxes=box, scores=sco, masks=mask)
                            results.append(result)  
       
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None: 
            coco_evaluator.update(res)
            coco_det_pred_json.extend(list(coco_evaluator.coco_eval['bbox'].cocoDt.anns.values()))
            if 'segm' in coco_evaluator.coco_eval:     
                coco_seg_pred_json.extend(list(coco_evaluator.coco_eval['segm'].cocoDt.anns.values()))     
  
    metric_logger.synchronize_between_processes()     
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    if test_only:    
        if model is not None:
            speed = dict(zip(['inference', 'postprocess'], (x.t / len(data_loader.dataset) * 1e3 for x in dt)))
            logger.info(GREEN + f'Test On BatchSize:{data_loader.batch_size}' + RESET)  
            logger.info(GREEN + f"Speed: {speed['inference']:.4f}ms inference, {speed['postprocess']:.4f}ms postprocess per image" + RESET)
            logger.info(GREEN + f"FPS(inference+postprocess): {1000 / (speed['inference'] + speed['postprocess']):.2f}" + RESET)
        else:    
            inference_speed = dt[0].t / len(data_loader.dataset) * 1e3   
            logger.info(GREEN + f'Test On BatchSize:{data_loader.batch_size}' + RESET)
            logger.info(GREEN + f"Speed: {inference_speed:.4f}ms inference per image" + RESET)    
            logger.info(GREEN + f"FPS(inference): {1000 / inference_speed:.2f}" + RESET)    

    if yolo_metrice:    
        get_yolo_det_metrice(logger, coco_evaluator, coco_det_pred_json, output_dir if test_only else None)
        if 'segm' in coco_evaluator.coco_eval:   
            get_yolo_seg_metrice(logger, coco_evaluator, coco_seg_pred_json, save_vis=False)
 
    if coco_evaluator is not None:
        logger.info(RED + "------------------------ COCO Metrice Start ------------------------" + RESET) 
        coco_evaluator.accumulate()
        coco_evaluator.summarize()  
        if test_only:
            logger.info(ORANGE + f"Saving coco pred[{output_dir / 'pred.json'}] json..." + RESET)
            with open(output_dir / 'pred_bbox.json', 'w') as f:
                json.dump(coco_det_pred_json, f)     
            logger.info(ORANGE + "save success." + RESET)
            
            for iouType in coco_evaluator.coco_gt:
                model_metrice_table = coco_evaluator_per_class(coco_evaluator, iouType)
                print(ORANGE, model_metrice_table, RESET)     
 
            try:     
                logger.info(RED + "------------------------ TIDE Metrice Start ------------------------" + RESET)  
                tide = TIDE()
                tide.evaluate_range(datasets.COCO(data_loader.dataset.ann_file), datasets.COCOResult(output_dir / 'pred_bbox.json'))    
                tide.summarize()
                tide.plot(out_dir=output_dir / 'tide_result')     
            except Exception as e:     
                logger.warning("TIDE diagnostics skipped: %s", e)

    stats = {}    
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()    
        if 'segm' in iou_types:    
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()  

    return stats, coco_evaluator

def distill_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, teahcer_model: torch.nn.Module, student_featureExt, teacher_featureExt,   
                    criterion: torch.nn.Module, feature_distill_criterion, logical_distill_criterion,    
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,  
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs): 
    model.train()
    teahcer_model.train()
    criterion.train()

    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)
    ema: ModelEMA = kwargs.get('ema', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)
    plot_train_batch_freq = kwargs.get('plot_train_batch_freq', 12)    
    output_dir = kwargs.get('output_dir', None)
    epoches = kwargs.get('epoches', -1)
    verbose_type = kwargs.get('verbose_type', 'origin')
    feature_loss_ratio = kwargs.get('feature_loss_ratio', 1.0) 
    logical_loss_ratio = kwargs.get('logical_loss_ratio', 1.0) 
    distill_loss_decay = kwargs.get('distill_loss_decay', 'constant')
    header = 'Epoch: {}/{}'.format(epoch, epoches)
 
    cur_iters = epoch * len(data_loader)
    
    if verbose_type == 'origin':   
        metric_logger = MetricLogger(delimiter="  ")
    else:
        metric_logger = MetricLogger_progress(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    pbar = enumerate(metric_logger.log_every(data_loader, print_freq if verbose_type == 'origin' else 1, header))  

    dt = [   
        Profile(device=device),  
        Profile(device=device),    
        Profile(device=device),
        Profile(device=device),     
        Profile(device=device)
    ]   
 
    for i, (samples, targets) in pbar:     
        if i % CLEAR_MEMORY_STEP == 0:    
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
   
        if distill_loss_decay == 'constant':   
            distill_decay = 1.0
        elif distill_loss_decay == 'cosine':
            eta_min, base_ratio, T_max = 0.01, 1.0, 10
            distill_decay = eta_min + (base_ratio - eta_min) * (1 + math.cos(math.pi * i / T_max)) / 2
        elif distill_loss_decay == 'linear': 
            distill_decay = ((1 - math.cos(i * math.pi / len(data_loader))) / 2) * (0.01 - 1) + 1
        elif distill_loss_decay == 'cosine_epoch':  
            eta_min, base_ratio, T_max = 0.01, 1.0, 10
            distill_decay = eta_min + (base_ratio - eta_min) * (1 + math.cos(math.pi * (cur_iters + i) / T_max)) / 2
        elif distill_loss_decay == 'linear_epoch':     
            distill_decay = ((1 - math.cos((cur_iters + i) * math.pi / (epoches * len(data_loader)))) / 2) * (0.01 - 1) + 1

        if epoch % plot_train_batch_freq == 0 and i == 0:
            _plot_training_modalities(samples, targets, data_loader, output_dir, epoch)
        with dt[0]: 
            samples = move_samples_to_device(samples, device, non_blocking=True)
            model_inputs = select_model_input_for_model(samples, model=model, key='rgb')     
            targets = move_samples_to_device(targets, device, non_blocking=True)
    
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))
   
        if feature_distill_criterion: 
            student_featureExt.clear_features()    
            teacher_featureExt.clear_features()

        with dt[1]:
            outputs = model(model_inputs, targets=targets)
            if feature_distill_criterion or logical_distill_criterion:
                with torch.no_grad():    
                    teacher_outputs = teahcer_model(model_inputs, targets=targets)   
 
        with dt[2]:     
            loss_dict = criterion(outputs, targets, **metas)
  
            if feature_distill_criterion:
                feature_distill_loss = feature_distill_criterion(student_featureExt.get_features_in_order(), teacher_featureExt.get_features_in_order()) * feature_loss_ratio * distill_decay    
                loss_dict['fea_loss'] = feature_distill_loss
            else:     
                loss_dict['fea_loss'] = torch.zeros(1, device=device)  
   
            if logical_distill_criterion:
                logical_distill_loss = logical_distill_criterion(outputs, teacher_outputs, targets) * logical_loss_ratio * distill_decay     
                loss_dict['log_loss'] = logical_distill_loss
            else:    
                loss_dict['log_loss'] = torch.zeros(1, device=device)   

            loss: torch.Tensor = sum(loss_dict.values())
  
        with dt[3]:
            optimizer.zero_grad()
            loss.backward()
 
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)     
            optimizer.step()
  
        with dt[4]:   
            if ema is not None:     
                ema.update(model)    
    
            if self_lr_scheduler:
                optimizer = lr_scheduler.step(cur_iters + i, optimizer)
            else:
                if lr_warmup_scheduler is not None:
                    lr_warmup_scheduler.step()

            loss_dict_reduced = dist_utils.reduce_dict(loss_dict)  
            loss_value = sum(loss_dict_reduced.values())   
            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value)) 
                print(loss_dict_reduced)
                sys.exit(1)     
  
            metric_logger.update(loss=loss_value, **loss_dict_reduced)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])    

            if writer and dist_utils.is_main_process() and global_step % 10 == 0:
                writer.add_scalar('Loss/total', loss_value.item(), global_step)
                writer.add_scalar('Distill/Decay', distill_decay, global_step)
                for j, pg in enumerate(optimizer.param_groups):   
                    writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)  
                for k, v in loss_dict_reduced.items():
                    writer.add_scalar(f'Loss/{k}', v.item(), global_step)   
  
    metric_logger.synchronize_between_processes()
    logger.info(f'Averaged stats:{metric_logger}')
    if TIME_DEBUG:   
        time_data = [x.t / len(data_loader) for x in dt]
        print(RED + f"Data_to_Device:{time_data[0]:.6f}s Inference:{time_data[1]:.6f}s Loss:{time_data[2]:.6f}s Weight_Update:{time_data[3]:.6f}s" + RESET)   
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
