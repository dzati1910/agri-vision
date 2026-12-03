"""
Motor de Fatiamento / Slicing Aided Hyper Inference (SAHI).

Resolve o gargalo de 'Small Object Detection' ao inspecionar imagens de smartphone 50MP+
em busca de pragas em escala milimétrica (Planococcus citri) sem degradação de resolução.

Modelo Matemático e de Memória:
- Reduzir uma imagem 8160x6120 para 640x640 causa uma redução de 12.75x em cada eixo,
  encolhendo uma ninfa de 30x30 px para ~2x2 px (perdida no ruído de interpolação).
- O SAHI gera uma grade de recortes (tile_w, tile_h) com passo de sobreposição (stride = tile - overlap),
  preservando 100% da fidelidade óptica.
- Os recortes são views de memória no array NumPy original (sem overhead de malloc para os recortes).
"""

from __future__ import annotations
from typing import List, Tuple, Sequence, Optional
import numpy as np

from src.core.interfaces import BaseSlicer
from src.domain.entities import TileWindow, Detection, BoundingBox


class SAHISlicer(BaseSlicer):
    """
    Fatiador de imagens em nível de produção com suporte a tamanhos de tile customizados,
    razões de sobreposição, edge-padding / boundary-clamping e geração de recortes zero-copy.
    """

    def __init__(
        self,
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_height_ratio: float = 0.20,
        overlap_width_ratio: float = 0.20,
        include_full_image: bool = True
    ) -> None:
        """
        Args:
            slice_height: Altura de cada janela em pixels.
            slice_width: Largura de cada janela em pixels.
            overlap_height_ratio: Fração de sobreposição ao longo da altura (0.0 a 0.8).
            overlap_width_ratio: Fração de sobreposição ao longo da largura (0.0 a 0.8).
            include_full_image: Se deve também avaliar um recorte escalado da imagem inteira
                                para contexto e grandes estruturas macro.
        """
        if slice_height <= 0 or slice_width <= 0:
            raise ValueError("Slice dimensions must be positive.")
        if not (0.0 <= overlap_height_ratio < 0.9):
            raise ValueError(f"overlap_height_ratio must be in [0, 0.9), got {overlap_height_ratio}")
        if not (0.0 <= overlap_width_ratio < 0.9):
            raise ValueError(f"overlap_width_ratio must be in [0, 0.9), got {overlap_width_ratio}")

        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_height_ratio = overlap_height_ratio
        self.overlap_width_ratio = overlap_width_ratio
        self.include_full_image = include_full_image

    def generate_windows(self, image_shape: Tuple[int, int, ...]) -> List[TileWindow]:
        """
        Calcula a grade de janelas cobrindo todo o canvas da imagem.
        Garante cobertura completa, limitando as bordas para evitar coordenadas fora dos limites.
        
        Args:
            image_shape: Tupla (height, width, channels) ou (height, width).
            
        Returns:
            Lista de instâncias TileWindow com coordenadas globais.
        """
        img_h, img_w = image_shape[:2]
        if img_h <= 0 or img_w <= 0:
            raise ValueError(f"Image dimensions must be positive integers, got shape: {image_shape}")

        step_y = max(1, int(self.slice_height * (1.0 - self.overlap_height_ratio)))
        step_x = max(1, int(self.slice_width * (1.0 - self.overlap_width_ratio)))

        # Determina coordenadas iniciais ao longo do eixo Y
        y_starts: List[int] = []
        cur_y = 0
        while cur_y + self.slice_height < img_h:
            y_starts.append(cur_y)
            cur_y += step_y
        # Garante que o limite inferior seja coberto
        y_starts.append(max(0, img_h - self.slice_height))
        y_starts = sorted(list(set(y_starts)))

        # Determina coordenadas iniciais ao longo do eixo X
        x_starts: List[int] = []
        cur_x = 0
        while cur_x + self.slice_width < img_w:
            x_starts.append(cur_x)
            cur_x += step_x
        # Garante que o limite direito seja coberto
        x_starts.append(max(0, img_w - self.slice_width))
        x_starts = sorted(list(set(x_starts)))

        windows: List[TileWindow] = []
        tile_id = 0

        for ymin in y_starts:
            ymax = min(img_h, ymin + self.slice_height)
            for xmin in x_starts:
                xmax = min(img_w, xmin + self.slice_width)
                windows.append(
                    TileWindow(
                        tile_id=tile_id,
                        xmin=xmin,
                        ymin=ymin,
                        xmax=xmax,
                        ymax=ymax
                    )
                )
                tile_id += 1

        return windows

    def crop_tile(self, image: np.ndarray, window: TileWindow) -> np.ndarray:
        """
        Extrai o tile da imagem.
        Em NumPy, isso retorna uma view (deslocamento de ponteiro contíguo) sempre que possível.
        Se o tile nas bordas for menor que (slice_width, slice_height),
        ele recebe padding com zeros (borda constante ou por reflexão) para corresponder às dimensões padrão do modelo.
        """
        h, w = image.shape[:2]
        crop = image[window.ymin:window.ymax, window.xmin:window.xmax]

        crop_h, crop_w = crop.shape[:2]
        if crop_h == self.slice_height and crop_w == self.slice_width:
            return crop

        # Aplica padding até as dimensões necessárias da fatia, se preciso
        pad_bottom = self.slice_height - crop_h
        pad_right = self.slice_width - crop_w
        if pad_bottom > 0 or pad_right > 0:
            if image.ndim == 3:
                padded = np.pad(crop, ((0, max(0, pad_bottom)), (0, max(0, pad_right)), (0, 0)), mode="constant")
            else:
                padded = np.pad(crop, ((0, max(0, pad_bottom)), (0, max(0, pad_right))), mode="constant")
            return padded

        return crop

    @staticmethod
    def map_tile_detections_to_global(
        tile_detections: Sequence[Detection],
        window: TileWindow,
        img_width: int,
        img_height: int
    ) -> List[Detection]:
        """
        Translada coordenadas de detecção do espaço local do tile para o espaço global da imagem.
        
        Args:
            tile_detections: Detecções preditas dentro do tile.
            window: Localização espacial do tile (xmin, ymin, xmax, ymax).
            img_width: Largura global da imagem.
            img_height: Altura global da imagem.
            
        Returns:
            Lista de Detections transladadas e recortadas para o canvas original.
        """
        if img_width <= 0 or img_height <= 0:
            raise ValueError(f"Image dimensions must be positive integers, got w={img_width}, h={img_height}")

        global_detections: List[Detection] = []
        for det in tile_detections:
            translated_box = det.bbox.translate(dx=window.xmin, dy=window.ymin)
            clipped_box = translated_box.clip(max_width=img_width, max_height=img_height)

            # Ignora caixas degeneradas inválidas após o recorte
            if clipped_box.area > 0:
                global_detections.append(
                    Detection(
                        bbox=clipped_box,
                        class_id=det.class_id,
                        class_name=det.class_name,
                        confidence=det.confidence
                    )
                )

        return global_detections
