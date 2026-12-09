# Modified for the READ release.
"""   
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.  
--------------------------------------------------------------------------------- 
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR) 
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""
  

from .deim import DEIM
   
from .matcher import HungarianMatcher  
from .hybrid_encoder import HybridEncoder, SimpleEncoder
from .hybrid_encoder_sfp import HybridEncoder_SFP
from .dfine_decoder import DFINETransformer
  

 
from .postprocessor import PostProcessor, SegPostProcessor, DQPostProcessor
from .deim_criterion import DEIMCriterion   

from CFPE_FULL_DCAR.encoder import CFPEFullDCARHybridEncoder
from CFPE_FULL_DCAR.encoder_nosera import CFPEFullDCARNoSERAEncoder
