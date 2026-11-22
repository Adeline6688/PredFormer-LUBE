
from .PredFormer import PredFormer
from .PredFormer_GeographicMask import PredFormer_GeographicMask

method_maps = {
    'predformer': PredFormer,
    'predformer_geographicmask': PredFormer_GeographicMask,
}

__all__ = [
    'method_maps', 'PredFormer', 'PredFormer_GeographicMask'
]