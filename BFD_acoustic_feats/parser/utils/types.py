import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from .annotation_schema import AnnotationSchema_T

CONFIG_FILE_NAME = "config.json"
MODEL_FILE_NAME = "model.pt"

# Noms des features prosodiques disponibles (ordre fixe = ordre dans le vecteur)
ALL_PROSODIC_FEATURES = ["dur_norm", "pause_before", "pause_after", "position_rel"]
N_PROSODIC_FEATURES = len(ALL_PROSODIC_FEATURES)


@dataclass
class ModelParams_T:
    embedding_type: str = "xlm-roberta-large"
    annotation_schema: AnnotationSchema_T = field(default_factory=AnnotationSchema_T)
    num_workers: int = 1
    batch_size: int = 16
    max_epoch: int = 15
    patience: int = 3
    # Which prosodic features to use; subset of ALL_PROSODIC_FEATURES.
    # Empty list = baseline (no prosodic features).
    prosodic_features: List[str] = field(default_factory=list)

    @staticmethod
    def from_model_path(model_path: Path) -> "ModelParams_T":
        with open(model_path / CONFIG_FILE_NAME, "r") as f:
            params_dict = json.load(f)
        model_params = ModelParams_T()
        model_params.__dict__.update(params_dict)
        if "annotation_schema" in params_dict:
            model_params.annotation_schema = AnnotationSchema_T.from_dict(
                params_dict["annotation_schema"]
            )
        return model_params


class DataclassJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        elif isinstance(o, Path):
            return str(o)
        return super().default(o)


@dataclass
class PredictionConfig:
    batch_size: int = 16
    num_workers: int = 1


@dataclass
class TrainingConfig(PredictionConfig):
    max_epochs: int = 15
    patience: int = 3
    ndigits: int = 3
    metadata: Dict[str, Any] = field(default_factory=lambda: {})
