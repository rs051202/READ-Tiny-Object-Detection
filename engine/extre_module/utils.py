import os, contextlib, platform, re, cv2   
import importlib.metadata     
import matplotlib.pyplot as plt    
import numpy as np
from pathlib import Path 
from tqdm import tqdm as tqdm_original    
from contextlib import contextmanager 

import torch   

RANK = int(os.getenv("RANK", -1))
VERBOSE = str(os.getenv("DEIM_VERBOSE", True)).lower() == "true"
TQDM_BAR_FORMAT = "{l_bar}{bar:10}{r_bar}" if VERBOSE else None
MACOS, LINUX, WINDOWS = (platform.system() == x for x in ["Darwin", "Linux", "Windows"])
   
def emojis(string=""):
    return string.encode().decode("ascii", "ignore") if WINDOWS else string 
  
class TryExcept(contextlib.ContextDecorator):
    
    def __init__(self, msg="", verbose=True):
        self.msg = msg 
        self.verbose = verbose
 
    def __enter__(self):
        pass
    
    def __exit__(self, exc_type, value, traceback):   
        if self.verbose and value:     
            print(emojis(f"{self.msg}{': ' if self.msg else ''}{value}"))     
        return True
  
def plt_settings(rcparams=None, backend="Agg"): 
    if rcparams is None: 
        rcparams = {"font.size": 11}     

    def decorator(func):

        def wrapper(*args, **kwargs):
            original_backend = plt.get_backend()   
            switch = backend.lower() != original_backend.lower()
            if switch:    
                plt.close("all")
                plt.switch_backend(backend)    
   
            try:  
                with plt.rc_context(rcparams):
                    result = func(*args, **kwargs)  
            finally:     
                if switch:   
                    plt.close("all") 
                    plt.switch_backend(original_backend)
            return result    
   
        return wrapper   
  
    return decorator    

def increment_path(path, exist_ok=False, sep="", mkdir=False):
    path = Path(path)
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")

        for n in range(2, 9999): 
            p = f"{path}{sep}{n}{suffix}"
            if not os.path.exists(p):
                break
        path = Path(p)

    if mkdir:     
        path.mkdir(parents=True, exist_ok=True)

    return path   

class TQDM(tqdm_original):     
    """
    A custom TQDM progress bar class that extends the original tqdm functionality.

    This class modifies the behavior of the original tqdm progress bar based on global settings and provides 
    additional customization options.     
 
    Attributes:
        disable (bool): Whether to disable the progress bar. Determined by the global VERBOSE setting and   
            any passed 'disable' argument.
        bar_format (str): The format string for the progress bar. Uses the global TQDM_BAR_FORMAT if not
            explicitly set.
     
    Methods:  
        __init__: Initializes the TQDM object with custom settings.    
     
    Examples:
        >>> from ultralytics.utils import TQDM  
        >>> for i in TQDM(range(100)):
        ...     # Your processing code here
        ...     pass     
    """
     
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)   
   
def parse_version(version="0.0.0") -> tuple:
    try:     
        return tuple(map(int, re.findall(r"\d+", version)[:3]))
    except Exception as e:    
        print(f"failure for parse_version({version}), returning (0, 0, 0): {e}")
        return 0, 0, 0

def check_version(
    current: str = "0.0.0",
    required: str = "0.0.0",
    name: str = "version",     
    hard: bool = False,
    verbose: bool = False,  
    msg: str = "",    
) -> bool:
    if not current:
        print(f"invalid check_version({current}, {required}) requested, please check values.")
        return True 
    elif not current[0].isdigit():
        try:
            name = current
            current = metadata.version(current)
        except metadata.PackageNotFoundError as e: 
            if hard:
                raise ModuleNotFoundError(f"{current} package is required but not installed") from e
            else:    
                return False

    if not required:
        return True  

    if "sys_platform" in required and (
        (WINDOWS and "win32" not in required)
        or (LINUX and "linux" not in required)
        or (MACOS and "macos" not in required and "darwin" not in required)
    ):  
        return True    
  
    op = ""  
    version = ""    
    result = True
    c = parse_version(current)
    for r in required.strip(",").split(","):    
        op, version = re.match(r"([^0-9]*)([\d.]+)", r).groups()
        if not op:
            op = ">="
        v = parse_version(version)
        if op == "==" and c != v:   
            result = False
        elif op == "!=" and c == v:
            result = False  
        elif op == ">=" and not (c >= v):   
            result = False   
        elif op == "<=" and not (c <= v):
            result = False   
        elif op == ">" and not (c > v):
            result = False   
        elif op == "<" and not (c < v):
            result = False
    if not result:
        warning = f"{name}{required} is required, but {name}=={current} is currently installed {msg}"
        if hard:
            raise ModuleNotFoundError(warning)
        if verbose:
            print(warning)
    return result

def read_device_model() -> str:
    return platform.release().lower()
     
def is_jetson(jetpack=None) -> bool:
    if jetson := ("tegra" in DEVICE_MODEL):  
        if jetpack:   
            try:     
                content = open("/etc/nv_tegra_release").read()
                version_map = {4: "R32", 5: "R35", 6: "R36"}
                return jetpack in version_map and version_map[jetpack] in content     
            except Exception: 
                return False
    return jetson

DEVICE_MODEL = read_device_model()  
IS_JETSON = is_jetson()

@contextmanager
def arange_patch(args):    
    """  
    Workaround for ONNX torch.arange incompatibility with FP16.
     
    https://github.com/pytorch/pytorch/issues/148041.  
    """
    if args.dynamic and args.half and args.format == "onnx":   
        func = torch.arange
 
        def arange(*args, dtype=None, **kwargs):
            return func(*args, **kwargs).to(dtype)
 
        torch.arange = arange
        yield   
        torch.arange = func
    else: 
        yield     

def smart_inference_mode():  
  
    def decorate(fn):
        """Apply appropriate torch decorator for inference mode based on torch version."""
        if torch.is_inference_mode_enabled():
            return fn
        else:
            return (torch.inference_mode)()(fn)    
 
    return decorate
   
def visualize_masks(masks, classes, class_names, title, scores=None): 
    if len(masks) == 0:
        return np.zeros((100, 100, 3), dtype=np.uint8) 
    
    h, w = masks[0].shape  
    
    vis_img = np.zeros((h, w, 3), dtype=np.uint8)
     
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(class_names), 3), dtype=np.uint8)     
    
    for i, (mask, cls) in enumerate(zip(masks, classes)):  
        color = colors[int(cls) % len(colors)]
        mask_bool = mask > 0   
        vis_img[mask_bool] = color * 0.6 + vis_img[mask_bool] * 0.4
 
    return vis_img
     
def create_comparison_plot(save_dir, label_masks, label_cls, pred_masks, pred_cls, pred_scores,  
                          class_names, image_id, iou_threshold=0.2, max_display=15):    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    
    if len(label_masks) > 0:
        gt_vis = visualize_masks(label_masks, label_cls, class_names, "Ground Truth")  
        axes[0].imshow(cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f'Ground Truth ({len(label_masks)} masks)', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        from collections import Counter 
        cls_counter = Counter([class_names[int(cls)] for cls in label_cls])    
        gt_text = "GT Classes:\n" + "\n".join([f"  {cls_name}: {count}" 
                                                for cls_name, count in sorted(cls_counter.items())])     
        
        axes[0].text(0.02, 0.98, gt_text, transform=axes[0].transAxes, 
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, pad=0.5))    
    else:
        axes[0].text(0.5, 0.5, 'No Ground Truth', ha='center', va='center', 
                    fontsize=16, color='red')    
        axes[0].axis('off')
     
    if len(pred_masks) > 0 and len(label_masks) > 0:
        pred_ious = []
        for pred_mask in pred_masks:
            max_iou = 0     
            for gt_mask in label_masks:
                iou = calculate_mask_iou(pred_mask, gt_mask)
                max_iou = max(max_iou, iou)    
            pred_ious.append(max_iou)    
        
        pred_ious = np.array(pred_ious)
        
        high_iou_indices = [i for i, iou in enumerate(pred_ious) if iou >= iou_threshold]
 
        if len(high_iou_indices) > 0:   
            filtered_pred_masks = pred_masks[high_iou_indices]   
            filtered_pred_cls = pred_cls[high_iou_indices]
            filtered_pred_ious = pred_ious[high_iou_indices]
            
            pred_vis = visualize_masks(filtered_pred_masks, filtered_pred_cls, class_names, "Predictions")    
            axes[1].imshow(cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)) 
            axes[1].set_title(f'Predictions ({len(filtered_pred_masks)}/{len(pred_masks)} masks, IoU≥{iou_threshold})',     
                            fontsize=14, fontweight='bold') 
            axes[1].axis('off')
   
            pred_info = list(zip(filtered_pred_cls, filtered_pred_ious))
            pred_info_sorted = sorted(pred_info, key=lambda x: x[1], reverse=True)     
            
            if len(pred_info_sorted) > max_display:  
                display_info = pred_info_sorted[:max_display] 
                pred_text = f"Top {max_display} Predictions (by IoU):\n"
            else:     
                display_info = pred_info_sorted
                pred_text = "Predictions (sorted by IoU):\n"    
            
            pred_text += "\n".join([f"  {class_names[int(cls)]}: IoU={iou:.3f}" 
                                   for cls, iou in display_info])  
  
            if len(pred_info_sorted) > max_display:   
                pred_text += f"\n  ... and {len(pred_info_sorted) - max_display} more"
  
            pred_text += f"\n\nIoU Stats:"   
            pred_text += f"\n  Mean: {np.mean(filtered_pred_ious):.3f}"
            pred_text += f"\n  Max: {np.max(filtered_pred_ious):.3f}"
            pred_text += f"\n  Min: {np.min(filtered_pred_ious):.3f}" 
            
            axes[1].text(0.02, 0.98, pred_text, transform=axes[1].transAxes, 
                        fontsize=9, verticalalignment='top', family='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9, pad=0.5))    
        else:
            axes[1].text(0.5, 0.5, f'No Predictions with IoU≥{iou_threshold}\n({len(pred_masks)} total predictions)', 
                        ha='center', va='center', fontsize=14, color='orange')   
            axes[1].axis('off')
    elif len(pred_masks) > 0 and len(label_masks) == 0:
        pred_vis = visualize_masks(pred_masks, pred_cls, class_names, "Predictions")
        axes[1].imshow(cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB)) 
        axes[1].set_title(f'Predictions ({len(pred_masks)} masks, No GT for IoU)', 
                        fontsize=14, fontweight='bold')  
        axes[1].axis('off')   
     
        from collections import Counter 
        pred_counter = Counter([class_names[int(cls)] for cls in pred_cls])   
        pred_text = "Pred Classes (No GT):\n" + "\n".join([f"  {cls_name}: {count}" 
                                                for cls_name, count in sorted(pred_counter.items())])  
        axes[1].text(0.02, 0.98, pred_text, transform=axes[1].transAxes, 
                    fontsize=10, verticalalignment='top', family='monospace',   
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9, pad=0.5))   
    else:
        axes[1].text(0.5, 0.5, 'No Predictions', ha='center', va='center',    
                    fontsize=16, color='red')
        axes[1].axis('off')    
    
    plt.suptitle(f'Image ID: {image_id}', fontsize=16, fontweight='bold')
    plt.tight_layout()    
    plt.savefig(str(save_dir / "comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
   

def calculate_mask_iou(mask1, mask2):    
    intersection = np.logical_and(mask1, mask2).sum()     
    union = np.logical_or(mask1, mask2).sum()     
    
    if union == 0:    
        return 0.0     
     
    return intersection / union  
