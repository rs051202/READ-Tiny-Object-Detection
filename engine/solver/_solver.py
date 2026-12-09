import os, json, shutil
import torch
import torch.nn as nn
import torch.distributed as dist
  
from datetime import datetime   
from pathlib import Path  
from typing import Dict     
import atexit
     
from ..data.dataset.coco_dataset import mscoco_category2label
from ..misc import dist_utils
from ..core import BaseConfig   
from ..extre_module.utils import increment_path
from ..logger_module import get_logger

RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
logger = get_logger(__name__)
  
def to(m: nn.Module, device: str):   
    if m is None:
        return None     
    return m.to(device)
     
     
def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():  
        if k.startswith('module.'):  
            new_state_dict[k[7:]] = v 
        else:    
            new_state_dict[k] = v  
    return new_state_dict
     
def sync_output_dir(output_dir, device):
    output_dir_bytes = output_dir.encode('utf-8')
    output_dir_tensor = torch.zeros(512, dtype=torch.uint8, device=device)
    output_dir_tensor[:len(output_dir_bytes)] = torch.tensor(list(output_dir_bytes), dtype=torch.uint8, device=device)   

    dist.broadcast(output_dir_tensor, src=0)

    output_dir_str = bytes(output_dir_tensor.tolist()).decode('utf-8').rstrip('\x00')
    return output_dir_str   
   
class BaseSolver(object):
    def __init__(self, cfg: BaseConfig) -> None:  
        self.cfg = cfg     
        self.obj365_ids = [ 
            0, 46, 5, 58, 114, 55, 116, 65, 21, 40, 176, 127, 249, 24, 56, 139, 92, 78, 99, 96,     
            144, 295, 178, 180, 38, 39, 13, 43, 120, 219, 148, 173, 165, 154, 137, 113, 145, 146,  
            204, 8, 35, 10, 88, 84, 93, 26, 112, 82, 265, 104, 141, 152, 234, 143, 150, 97, 2,
            50, 25, 75, 98, 153, 37, 73, 115, 132, 106, 61, 163, 134, 277, 81, 133, 18, 94, 30,
            169, 70, 328, 226
        ]
    def _setup(self, eval=False):
        cfg = self.cfg
        if cfg.device: 
            device = torch.device(cfg.device)   
        else:   
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = cfg.model   
   
        if self.cfg.tuning:     
            logger.info(f'Tuning checkpoint from {self.cfg.tuning}')
            self.load_tuning_state(self.cfg.tuning)   
   
        self.model = dist_utils.warp_model(    
            self.model.to(device), sync_bn=cfg.sync_bn, find_unused_parameters=cfg.find_unused_parameters 
        )   

        self.criterion = self.to(cfg.criterion, device)  
        self.postprocessor = self.to(cfg.postprocessor, device)
    
        self.ema = self.to(cfg.ema, device)
        self.scaler = cfg.scaler

        self.device = device
        self.last_epoch = self.cfg.last_epoch    

        if eval:
            self.output_dir = Path(f'{str(Path(cfg.output_dir))}_eval')
        elif self.cfg.resume:
            self.output_dir = Path(os.path.dirname(str(self.cfg.resume)))   
        else:    
            if dist_utils.is_main_process():
                self.output_dir = increment_path(cfg.output_dir)   
            else:     
                self.output_dir = "tmp"    
 
        if dist_utils.is_dist_available_and_initialized():
            self.output_dir = Path(sync_output_dir(str(self.output_dir), device))

        cfg.output_dir = self.output_dir    
        logger.info(RED  + f"output_dir:{str(self.output_dir)}" + RESET)     
        if dist_utils.is_main_process():     
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = cfg.writer 

        if self.writer:
            atexit.register(self.writer.close)    
            if dist_utils.is_main_process():
                self.writer.add_text('config', '{:s}'.format(cfg.__repr__()), 0)

    def cleanup(self):
        if self.writer:   
            atexit.register(self.writer.close)

    def train(self):
        self._setup()   
        self.optimizer = self.cfg.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler  
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler

        self.train_dataloader = dist_utils.warp_loader( 
            self.cfg.train_dataloader, shuffle=self.cfg.train_dataloader.shuffle   
        )
        self.val_dataloader = dist_utils.warp_loader(   
            self.cfg.val_dataloader, shuffle=self.cfg.val_dataloader.shuffle
        )
 
        self.evaluator = self.cfg.evaluator  
 
        if self.cfg.resume:    
            logger.info(f'Resume checkpoint from {self.cfg.resume}')
            self.load_resume_state(self.cfg.resume)
  
    def eval(self):
        self._setup(eval=True)    

        self.val_dataloader = dist_utils.warp_loader(    
            self.cfg.val_dataloader, shuffle=self.cfg.val_dataloader.shuffle    
        )
    
        self.evaluator = self.cfg.evaluator
 
        if self.cfg.resume:    
            logger.info(f'Resume checkpoint from {self.cfg.resume}') 
            self.load_resume_state(self.cfg.resume)
 
    def to(self, module, device):
        return module.to(device) if hasattr(module, 'to') else module
     
    def state_dict(self):
        state = {}     
        state['date'] = datetime.now().isoformat()     
        state['name'] = self.train_dataloader.dataset.category2name
        if self.train_dataloader.dataset.remap_mscoco_category:     
            state['name'] = {mscoco_category2label[i]:k for i, k in self.train_dataloader.dataset.category2name.items()}
 
        state['last_epoch'] = self.last_epoch
     
        for k, v in self.__dict__.items():
            if hasattr(v, 'state_dict'):     
                v = dist_utils.de_parallel(v) 
                state[k] = v.state_dict()

        return state

    def load_state_dict(self, state):   
        if 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            logger.info('Load last_epoch')

        for k, v in self.__dict__.items():     
            if hasattr(v, 'load_state_dict') and k in state:
                v = dist_utils.de_parallel(v)
                v.load_state_dict(state[k])  
                logger.info(f'Load {k}.state_dict')
    
            if hasattr(v, 'load_state_dict') and k not in state:  
                if k == 'ema':   
                    model = getattr(self, 'model', None)     
                    if model is not None:  
                        ema = dist_utils.de_parallel(v)    
                        model_state_dict = remove_module_prefix(model.state_dict())  
                        ema.load_state_dict({'module': model_state_dict})
                        logger.info(f'Load {k}.state_dict from model.state_dict')
                else: 
                    logger.info(f'Not load {k}.state_dict')   
     
    def load_resume_state(self, path: str):
        dist_utils.Multiprocess_sync()
   
        logger.info(f'Lodding Weights From Model-Path:{path} ...')
        """Load resume"""    
        if path.startswith('http'): 
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu') 
        else:  
            state = torch.load(path, map_location='cpu')
        
        state['model'] = {k: v for k, v in state['model'].items() if not any(x in k for x in ['total_ops', 'total_params'])}

        self.load_state_dict(state) 
 
    def load_tuning_state(self, path: str):     
        if path.startswith('http'):
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu') 
   
        module = dist_utils.de_parallel(self.model) 

        if 'ema' in state:    
            pretrain_state_dict = state['ema']['module'] 
        else:
            pretrain_state_dict = state['model'] 

        try:
            adjusted_state_dict = self._adjust_head_parameters(module.state_dict(), pretrain_state_dict)  
            stat, infos = self._matched_state(module.state_dict(), adjusted_state_dict)
        except Exception:  
            stat, infos = self._matched_state(module.state_dict(), pretrain_state_dict)
  
        module.load_state_dict(stat, strict=False) 
        logger.info(f'Load model.state_dict, {infos}')     
    
    @staticmethod
    def _matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
        missed_list = []   
        unmatched_list = []
        matched_state = {}
        for k, v in state.items():
            if k in params: 
                if v.shape == params[k].shape:
                    matched_state[k] = params[k]
                else:   
                    unmatched_list.append(k)
            else:    
                missed_list.append(k)
     
        return matched_state, {'missed': missed_list, 'unmatched': unmatched_list}     
   
    def _adjust_head_parameters(self, cur_state_dict, pretrain_state_dict):
        if pretrain_state_dict['decoder.denoising_class_embed.weight'].size() != \
                cur_state_dict['decoder.denoising_class_embed.weight'].size():
            del pretrain_state_dict['decoder.denoising_class_embed.weight']    
     
        head_param_names = [
            'decoder.enc_score_head.weight',  
            'decoder.enc_score_head.bias'    
        ] 
        for i in range(8):    
            head_param_names.append(f'decoder.dec_score_head.{i}.weight')
            head_param_names.append(f'decoder.dec_score_head.{i}.bias')    
  
        adjusted_params = []    

        for param_name in head_param_names:
            if param_name in cur_state_dict and param_name in pretrain_state_dict:
                cur_tensor = cur_state_dict[param_name]  
                pretrain_tensor = pretrain_state_dict[param_name]   
                adjusted_tensor = self.map_class_weights(cur_tensor, pretrain_tensor)
                if adjusted_tensor is not None:
                    pretrain_state_dict[param_name] = adjusted_tensor     
                    adjusted_params.append(param_name)     
                else:    
                    logger.warning(f"Cannot adjust parameter '{param_name}' due to size mismatch.")
  
        return pretrain_state_dict    

    def map_class_weights(self, cur_tensor, pretrain_tensor):   
        """Map class weights from pretrain model to current model based on class IDs."""
        if pretrain_tensor.size() == cur_tensor.size():
            return pretrain_tensor 

        adjusted_tensor = cur_tensor.clone()  
        adjusted_tensor.requires_grad = False

        if pretrain_tensor.size() > cur_tensor.size():
            for coco_id, obj_id in enumerate(self.obj365_ids):
                adjusted_tensor[coco_id] = pretrain_tensor[obj_id+1]     
        else:    
            for coco_id, obj_id in enumerate(self.obj365_ids):
                adjusted_tensor[obj_id+1] = pretrain_tensor[coco_id] 

        return adjusted_tensor

    def fit(self):    
        raise NotImplementedError('')
    
    def val(self):
        raise NotImplementedError('')

class ModelSaverFunc:    
    def __init__(self, trainer):
        self.trainer = trainer    
    
    def __enter__(self):
        self.trainer.criterion.reset_model()  
    
    def __exit__(self, *args):
        self.trainer.criterion.set_model(self.trainer.model)    
        return False
