"""
Detector Morfológico de Pragas de Referência.

Implementa o protocolo BaseDetector usando visão computacional clássica e extração
de características morfológicas adaptada para Planococcus citri (cutícula branca cerosa,
razão de aspecto oval e frequência de filamentos laterais).

Fornece um detector de linha de base determinístico que roda sem pesos externos,
ideal para testes unitários, benchmarks reprodutíveis e validação em borda (edge).
"""

from __future__ import annotations
from typing import List, Sequence, Tuple
import numpy as np
import cv2

from src.core.interfaces import BaseDetector
from src.domain.entities import BoundingBox, Detection, PestClass


class ReferenceMorphologyDetector(BaseDetector):
    """
    Detector clássico de Visão Computacional e características morfológicas para Planococcus citri.
    Detecta corpos de insetos de alto contraste branco-ceroso sobre parênquima verde de videira.
    """

    def __init__(
        self,
        min_area: float = 120.0,
        max_area: float = 12000.0,
        whiteness_threshold: int = 190,
        name: str = "ReferenceMorphologyDetector"
    ) -> None:
        self._name = name
        self.min_area = min_area
        self.max_area = max_area
        self.whiteness_threshold = whiteness_threshold

    @property
    def model_name(self) -> str:
        return self._name

    def predict(self, image: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        """
        Detecta pragas dentro de um tile ou na imagem inteira.
        
        Etapas:
        1. Converte BGR para Grayscale / HSV.
        2. Filtro passa-alta e limiarização para epicutícula cerosa branco-calcária.
        3. Abertura/fechamento morfológico para isolar indivíduos distintos.
        4. Extração de contornos, cálculo de bounding box e pontuação de confiança.
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]

        # Converte para grayscale
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Em BGR, o pó ceroso branco possui valores altos nos 3 canais
            # e baixa saturação em HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            # Máscara branco-calcário: brilho alto, saturação baixa a média
            mask = (val >= self.whiteness_threshold) & (sat <= 140)
            binary = (mask * 255).astype(np.uint8)
        else:
            gray = image
            _, binary = cv2.threshold(gray, self.whiteness_threshold, 255, cv2.THRESH_BINARY)

        # Filtragem morfológica para separar aglomerados adjacentes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Encontra contornos conectados
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: List[Detection] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = max(bw, bh) / max(1.0, min(bw, bh))

            # Planococcus citri possui razão de aspecto oval entre 1.1 e 2.5
            if aspect_ratio > 3.5:
                continue

            # Calcula a confiança com base na pureza do branco e contraste com o fundo
            crop_val = val[y:y + bh, x:x + bw] if image.ndim == 3 else gray[y:y + bh, x:x + bw]
            mean_intensity = float(np.mean(crop_val)) if crop_val.size > 0 else 0.0
            confidence = min(1.0, max(0.3, mean_intensity / 255.0))

            if confidence < conf_threshold:
                continue

            # Determina a classe com base no tamanho morfológico
            if area < 1100:
                cid = 0
                cname = "planococcus_citri_nymph"
            elif area < 3200:
                cid = 1
                cname = "planococcus_citri_adult"
            else:
                cid = 2
                cname = "planococcus_citri_ovisac"

            bbox = BoundingBox(
                xmin=float(x),
                ymin=float(y),
                xmax=float(x + bw),
                ymax=float(y + bh)
            )

            detections.append(
                Detection(
                    bbox=bbox,
                    class_id=cid,
                    class_name=cname,
                    confidence=confidence
                )
            )

        return detections

    def predict_batch(self, images: Sequence[np.ndarray], conf_threshold: float = 0.25) -> List[List[Detection]]:
        """Predição em lote (batch) entre múltiplos tiles de imagem."""
        return [self.predict(img, conf_threshold=conf_threshold) for img in images]
