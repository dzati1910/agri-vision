"""
Entidades de Domínio para o Portfólio de Visão Computacional Agrícola.
Implementa value objects robustos e imutáveis seguindo princípios de Clean Architecture e SOLID.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple, List, Dict, Any, Optional
import numpy as np


class PestClass(str, Enum):
    """Categorias de pragas-alvo conforme a entomologia agrícola."""
    NYMPH = "planococcus_citri_nymph"
    ADULT = "planococcus_citri_adult"
    OVISAC = "planococcus_citri_ovisac"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """
    Value Object imutável que representa uma bounding box alinhada aos eixos.
    As coordenadas são armazenadas no espaço absoluto de pixels: (xmin, ymin, xmax, ymax).
    
    Analogia em C:
    Equivalente a uma struct contígua com 4 campos float64:
    typedef struct { double xmin, ymin, xmax, ymax; } BoundingBox;
    """
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        if self.xmax < self.xmin:
            raise ValueError(f"Invalid bounding box: xmax ({self.xmax}) < xmin ({self.xmin})")
        if self.ymax < self.ymin:
            raise ValueError(f"Invalid bounding box: ymax ({self.ymax}) < ymin ({self.ymin})")

    @property
    def width(self) -> float:
        """Largura em pixels."""
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        """Altura em pixels."""
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        """Área da superfície em pixels quadrados."""
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        """Coordenadas (cx, cy) do centroide."""
        return (self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0

    @property
    def aspect_ratio(self) -> float:
        """Razão Largura / Altura."""
        h = self.height
        return self.width / h if h > 0 else 0.0

    def to_xyxy(self) -> Tuple[float, float, float, float]:
        """Retorna (xmin, ymin, xmax, ymax)."""
        return self.xmin, self.ymin, self.xmax, self.ymax

    def to_xywh(self) -> Tuple[float, float, float, float]:
        """Retorna (xmin, ymin, width, height) em pixels absolutos."""
        return self.xmin, self.ymin, self.width, self.height

    def to_yolo(self, img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """
        Normaliza coordenadas para o formato YOLO: (norm_cx, norm_cy, norm_w, norm_h).
        Os valores são limitados entre 0.0 e 1.0.
        """
        if img_width <= 0 or img_height <= 0:
            raise ValueError("Image dimensions must be positive integers.")
        cx, cy = self.center
        norm_cx = max(0.0, min(1.0, cx / img_width))
        norm_cy = max(0.0, min(1.0, cy / img_height))
        norm_w = max(0.0, min(1.0, self.width / img_width))
        norm_h = max(0.0, min(1.0, self.height / img_height))
        return norm_cx, norm_cy, norm_w, norm_h

    @classmethod
    def from_yolo(cls, norm_cx: float, norm_cy: float, norm_w: float, norm_h: float,
                  img_width: int, img_height: int) -> BoundingBox:
        """Constrói uma BoundingBox a partir de coordenadas YOLO normalizadas."""
        if img_width <= 0 or img_height <= 0:
            raise ValueError(f"Image dimensions must be positive integers, got: {img_width}x{img_height}")
        if norm_w < 0.0 or norm_h < 0.0:
            raise ValueError(f"Normalized width and height must be non-negative, got w={norm_w}, h={norm_h}")
        cx = norm_cx * img_width
        cy = norm_cy * img_height
        w = norm_w * img_width
        h = norm_h * img_height
        xmin = cx - w / 2.0
        ymin = cy - h / 2.0
        xmax = cx + w / 2.0
        ymax = cy + h / 2.0
        return cls(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BoundingBox:
        """Constrói uma BoundingBox a partir do canto superior esquerdo (x, y) e das dimensões (w, h)."""
        return cls(xmin=x, ymin=y, xmax=x + w, ymax=y + h)

    def clip(self, max_width: int, max_height: int) -> BoundingBox:
        """Recorta as coordenadas para caber em [0, max_width] e [0, max_height]."""
        if max_width <= 0 or max_height <= 0:
            raise ValueError(f"Clipping bounds must be positive, got max_width={max_width}, max_height={max_height}")
        c_xmin = max(0.0, min(float(max_width), self.xmin))
        c_ymin = max(0.0, min(float(max_height), self.ymin))
        c_xmax = max(0.0, min(float(max_width), self.xmax))
        c_ymax = max(0.0, min(float(max_height), self.ymax))
        return BoundingBox(xmin=c_xmin, ymin=c_ymin, xmax=max(c_xmin, c_xmax), ymax=max(c_ymin, c_ymax))

    def translate(self, dx: float, dy: float) -> BoundingBox:
        """Translada a bounding box por (dx, dy). Usado na reprojeção de coordenadas do SAHI."""
        return BoundingBox(
            xmin=self.xmin + dx,
            ymin=self.ymin + dy,
            xmax=self.xmax + dx,
            ymax=self.ymax + dy
        )

    def intersection(self, other: BoundingBox) -> float:
        """Calcula a área de interseção com outra box em pixels quadrados."""
        ixmin = max(self.xmin, other.xmin)
        iymin = max(self.ymin, other.ymin)
        ixmax = min(self.xmax, other.xmax)
        iymax = min(self.ymax, other.ymax)
        w = max(0.0, ixmax - ixmin)
        h = max(0.0, iymax - iymin)
        return w * h

    def intersects(self, other: BoundingBox) -> bool:
        """Retorna True se esta box se sobrepõe a outra box com qualquer área positiva."""
        return self.intersection(other) > 0.0

    def iou(self, other: BoundingBox) -> float:
        """
        Calcula Intersection-over-Union (Índice de Jaccard) com outra box.
        Fórmula: IoU = Area(A ∩ B) / Area(A ∪ B)
        """
        inter_area = self.intersection(other)
        union_area = self.area + other.area - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area


@dataclass(frozen=True, slots=True)
class Detection:
    """
    Representação imutável de um candidato de detecção de objeto.
    """
    bbox: BoundingBox
    class_id: int
    class_name: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence score must be in [0, 1], got {self.confidence}")

    def with_offset(self, dx: float, dy: float) -> Detection:
        """Retorna uma nova Detection com coordenadas da bounding box transladadas."""
        return Detection(
            bbox=self.bbox.translate(dx, dy),
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence
        )


@dataclass(frozen=True, slots=True)
class TileWindow:
    """
    Define uma fatia/recorte espacial dentro de uma imagem de alta resolução.
    Segue a convenção de fatiamento de matrizes NumPy: img[ymin:ymax, xmin:xmax].
    """
    tile_id: int
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin


@dataclass
class LeafSample:
    """
    Representa uma amostra visual agronômica com leituras multimodais de sensor.
    Conecta detecções de Visão Computacional com dados fisiológicos da planta.
    """
    sample_id: str
    plant_id: str
    treatment: str
    spad_reading: float
    image_shape: Tuple[int, int, int]
    ground_truth: List[Detection] = field(default_factory=list)
    image_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def pest_count(self) -> int:
        return len(self.ground_truth)

    @property
    def is_infested(self) -> bool:
        return self.pest_count > 0
