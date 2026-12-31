from importlib.metadata import PackageNotFoundError, version

from .data_transforms import normalization
from .model_v2 import TROGDORv2
from .predict import predict_chromosome, predict_genome
from .predict_v2 import (
    bundle_checkpoint_v2,
    load_trogdor_v2,
    predict_genome_v2,
    run_pipeline_v2,
)
from .trogdor import TROGDOR

try:
    __version__ = version("trogdor")
except PackageNotFoundError:
    __version__ = "unknown"
