import os as _os

if _os.environ.get("BEARTYPE"):
    from beartype.claw import beartype_this_package as _bt
    _bt()

from .config import SteeringConfig, REGISTRY, register
from .extract import record_activations
from .attach import attach, detach, save, load, train
from .calibrate import measure_kl, calibrate_iso_kl
from . import variants  # noqa: F401  triggers method + config registration
from .vector import Vector

from .variants.mean_diff import MeanDiffC
from .variants.pca import PCAC
from .variants.topk_clusters import TopKClustersC
from .variants.cosine_gated import CosineGatedC
from .variants.sspace import SSpaceC
from .variants.sspace_pca import SSpacePCAC
from .variants.corda_pca import CordaPCAC
from .variants.sspace_ablate import SSpaceAblateC
from .variants.sspace_scale import SSpaceScaleC
from .variants.sspace_pool import SSpacePoolC
from .variants.spherical import SphericalC
from .variants.directional_ablation import DirectionalAblationC
from .variants.chars import CHaRSC
from .variants.linear_act import LinearAcTC
from .variants.angular_steering import AngularSteeringC
from .variants.random import RandomC
from .variants.slow_proj import SlowProjC
from .variants.slow_mode import SlowModeC
from .variants.fast_proj import FastProjC
from .variants.rand_proj import RandProjC
from .variants.value_gram import ValueGramC
from .variants.cache_mean_diff import CacheMeanDiffC
from .variants.vjp_resid import VjpResidC
from .variants.vjp_value import VjpValueC
from .variants.query_steer import QuerySteerC
from .variants.head_out import HeadOutC, load_head_examples
from .variants.sink_split import SinkSplitC, SinkSplitResidC
from .variants.kv_prefix import KVPrefixC
from .variants.lora1_attn_out import Lora1AttnOutC
from .variants.natkv import NatKVC

__all__ = [
    "SteeringConfig",
    "MeanDiffC",
    "PCAC",
    "TopKClustersC",
    "CosineGatedC",
    "SSpaceC",
    "SSpacePCAC",
    "CordaPCAC",
    "SSpaceAblateC",
    "SSpaceScaleC",
    "SSpacePoolC",
    "SphericalC",
    "DirectionalAblationC",
    "CHaRSC",
    "LinearAcTC",
    "AngularSteeringC",
    "RandomC",
    "SlowProjC",
    "SlowModeC",
    "FastProjC",
    "RandProjC",
    "ValueGramC",
    "CacheMeanDiffC",
    "VjpResidC",
    "VjpValueC",
    "QuerySteerC",
    "HeadOutC",
    "load_head_examples",
    "SinkSplitC",
    "SinkSplitResidC",
    "KVPrefixC",
    "Lora1AttnOutC",
    "NatKVC",
    "record_activations",
    "train",
    "attach",
    "detach",
    "save",
    "load",
    "measure_kl",
    "calibrate_iso_kl",
    "REGISTRY",
    "register",
    "Vector",
]
