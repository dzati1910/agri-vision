"""
Interfaces centrais e protocolos abstratos que definem os contratos para detectors,
slicers, dataset splitters e model exporters (Clean Architecture / Dependency Inversion).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple, Sequence, Optional, Protocol, runtime_checkable
import numpy as np

from src.domain.entities import Detection, TileWindow, LeafSample


@runtime_checkable
class BaseDetector(Protocol):
    """
    Protocolo que define o contrato do motor de detecção.
    Desacopla pipelines de alto nível (SAHI) de modelos de baixo nível (YOLO, ONNX, Torch).
    """
    @property
    def model_name(self) -> str:
        """Retorna o identificador do modelo."""
        ...

    def predict(self, image: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        """
        Executa detecção de objetos em uma única imagem (H, W, C) uint8 RGB/BGR.
        """
        ...

    def predict_batch(self, images: Sequence[np.ndarray], conf_threshold: float = 0.25) -> List[List[Detection]]:
        """
        Executa inferência vetorizada/em lote (batch) sobre uma sequência de tiles da imagem.
        """
        ...


class BaseSlicer(ABC):
    """
    Contrato abstrato para fatiamento espacial de imagens (tiling estilo SAHI).
    """
    @abstractmethod
    def generate_windows(self, image_shape: Tuple[int, int, ...]) -> List[TileWindow]:
        """Gera grade de tiling com sobreposição especificada e tratamento de bordas."""
        pass

    @abstractmethod
    def crop_tile(self, image: np.ndarray, window: TileWindow) -> np.ndarray:
        """Extrai a fatia da imagem correspondente à janela."""
        pass


class BaseDatasetSplitter(ABC):
    """
    Contrato abstrato para divisão de datasets garantindo integridade científica
    contra pseudorrepetição e data leakage.
    """
    @abstractmethod
    def split(
        self,
        samples: Sequence[LeafSample],
        n_splits: int = 5,
        shuffle: bool = True,
        seed: int = 42
    ) -> List[Tuple[List[LeafSample], List[LeafSample]]]:
        """
        Divide o dataset em uma lista de folds (train_samples, validation_samples).
        """
        pass
