"""
Gerador Sintético de Dados Agronômicos em Alta Resolução.

Gera canvases procedurais realistas de folhas de videira (Vitis vinifera) com:
1. Venação foliar primária e secundária procedural.
2. Gradientes espaciais de clorofila e manchas cloróticas.
3. Colônias de Planococcus citri (cochonilha-farinhenta) com texturas de filamentos cerosos,
   aderindo biologicamente às nervuras foliares e axilas do pecíolo.
4. Leituras do sensor de clorofila SPAD-502 inversamente correlacionadas à contagem de insetos (densidade óptica de Beer-Lambert).
"""

from __future__ import annotations
import math
import random
from typing import List, Tuple, Optional
import numpy as np
import cv2

from src.domain.entities import BoundingBox, Detection, LeafSample, PestClass


class SyntheticVinePestGenerator:
    """
    Gerador procedural para imagens de folhas de videira em alta resolução com pragas microscópicas.
    Projetado para benchmarking controlado de inferência SAHI vs Standard Resize.
    """

    def __init__(self, seed: Optional[int] = 42) -> None:
        # RNGs locais à instância — NÃO altera o estado global de random/numpy.
        # Isso torna a geração paralela de datasets thread-safe e reprodutível.
        self._rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)

    def generate_sample(
        self,
        sample_id: str,
        plant_id: str,
        treatment: str = "T2",
        width: int = 3840,
        height: int = 2160,
        pest_count: Optional[int] = None
    ) -> Tuple[np.ndarray, LeafSample]:
        """
        Cria uma imagem de folha em alta resolução com anotações de ground truth de pragas.
        
        Args:
            sample_id: Identificador único da imagem.
            plant_id: Identificador biológico da planta (ex.: 'PLANT_07').
            treatment: Nível de tratamento experimental ('T0', 'T1', 'T2', 'T3').
            width: Largura da imagem em pixels (ex.: 3840 para 4K UHD ou 8160 para 50MP).
            height: Altura da imagem em pixels.
            pest_count: Contagem específica de pragas ou determinada aleatoriamente pelo tratamento.
            
        Returns:
            Tupla de (image_bgr_numpy, leaf_sample_entity).
        """
        # Determina a distribuição de pragas pelo nível de tratamento
        if pest_count is None:
            if treatment == "T0":  # Controle: zero pragas
                n_pests = 0
            elif treatment == "T1":  # Infestação leve
                n_pests = self._py_rng.randint(3, 8)
            elif treatment == "T2":  # Infestação moderada
                n_pests = self._py_rng.randint(12, 25)
            elif treatment == "T3":  # Infestação severa
                n_pests = self._py_rng.randint(35, 60)
            else:
                n_pests = self._py_rng.randint(5, 20)
        else:
            n_pests = pest_count

        # Simulação fisiológica da leitura SPAD-502:
        # Videira saudável SPAD ~ 46.0 - 52.0. Infestação severa cai para ~ 22.0 - 28.0
        base_spad = 48.0 - (0.45 * n_pests) + self._py_rng.uniform(-1.5, 1.5)
        spad_value = max(18.0, min(55.0, round(base_spad, 1)))

        # 1. Canvas base da folha com gradiente de clorofila
        # OpenCV usa ordenação BGR: [B, G, R]
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        # Verde base da folha (parênquima saudável de Vitis vinifera)
        # Verde floresta/oliva profundo com ruído sutil
        base_b = self._py_rng.randint(25, 40)
        base_g = self._py_rng.randint(110, 140)
        base_r = self._py_rng.randint(35, 55)

        canvas[:, :] = [base_b, base_g, base_r]

        # Adiciona ruído gaussiano de textura para simular a cutícula celular
        noise = self._rng.normal(0, 7, (height, width, 3)).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 2. Desenha nervuras foliares procedurais (primária + secundárias)
        # Planococcus citri agrega-se biologicamente ao longo das nervuras para se alimentar da seiva do floema
        center_x = width // 2
        petiole_y = int(height * 0.95)
        apex_y = int(height * 0.1)

        vein_color = (base_b + 25, base_g + 35, base_r + 30)  # Verde pálido mais claro

        # Nervura central primária (do pecíolo ao ápice)
        cv2.line(canvas, (center_x, petiole_y), (center_x, apex_y), vein_color, thickness=max(4, width // 400))

        # Nervuras laterais secundárias irradiando para fora
        num_lateral_pairs = 7
        vein_endpoints: List[Tuple[int, int]] = []

        for i in range(1, num_lateral_pairs + 1):
            fraction = i / (num_lateral_pairs + 1)
            vy = int(petiole_y - fraction * (petiole_y - apex_y))
            # Ângulo para cima
            offset_y = int(height * 0.15)
            left_x = int(width * 0.15)
            right_x = int(width * 0.85)

            cv2.line(canvas, (center_x, vy), (left_x, vy - offset_y), vein_color, thickness=max(2, width // 600))
            cv2.line(canvas, (center_x, vy), (right_x, vy - offset_y), vein_color, thickness=max(2, width // 600))

            vein_endpoints.append((center_x, vy))
            vein_endpoints.append((left_x, vy - offset_y))
            vein_endpoints.append((right_x, vy - offset_y))

        # 3. Adiciona manchas de clorose (amarelecimento) se a contagem de pragas for alta (fumagina / drenagem de seiva)
        if n_pests > 10:
            for _ in range(min(15, n_pests // 3)):
                cx = self._py_rng.randint(int(width * 0.2), int(width * 0.8))
                cy = self._py_rng.randint(int(height * 0.2), int(height * 0.8))
                radius = self._py_rng.randint(width // 40, width // 15)
                # Sobreposição amarelo clorótico [B, G, R]
                cv2.circle(canvas, (cx, cy), radius, (30, 180, 200), -1)
            # Suaviza a clorose no tecido foliar
            canvas = cv2.GaussianBlur(canvas, (51, 51), 0)

        # 4. Sintetiza pragas Planococcus citri
        detections: List[Detection] = []

        for p_idx in range(n_pests):
            # 80% de chance de estar perto de uma nervura, 20% aleatório na lâmina foliar
            if self._py_rng.random() < 0.80 and vein_endpoints:
                anchor = self._py_rng.choice(vein_endpoints)
                px = int(np.clip(
                    anchor[0] + self._rng.normal(0, width * 0.05),
                    width * 0.1, width * 0.9
                ))
                py = int(np.clip(
                    anchor[1] + self._rng.normal(0, height * 0.05),
                    height * 0.1, height * 0.9
                ))
            else:
                px = self._py_rng.randint(int(width * 0.15), int(width * 0.85))
                py = self._py_rng.randint(int(height * 0.15), int(height * 0.85))

            # Determina o estágio de desenvolvimento da praga
            stage_roll = self._py_rng.random()
            if stage_roll < 0.60:
                stage = PestClass.NYMPH
                cid = 0
                cname = "planococcus_citri_nymph"
                # Tamanho da ninfa: 1.5 - 2.5 mm -> aprox. 18 - 32 pixels em alta resolução
                w_px = self._py_rng.randint(18, 30)
                h_px = int(w_px * self._py_rng.uniform(1.2, 1.5))
            elif stage_roll < 0.85:
                stage = PestClass.ADULT
                cid = 1
                cname = "planococcus_citri_adult"
                # Tamanho da fêmea adulta: 3.0 - 4.5 mm -> aprox. 34 - 55 pixels
                w_px = self._py_rng.randint(32, 50)
                h_px = int(w_px * self._py_rng.uniform(1.3, 1.6))
            else:
                stage = PestClass.OVISAC
                cid = 2
                cname = "planococcus_citri_ovisac"
                # Massa algodonosa do ovissaco
                w_px = self._py_rng.randint(45, 70)
                h_px = int(w_px * self._py_rng.uniform(1.1, 1.4))

            # Desenha a morfologia da praga no canvas
            # Corpo: oval com revestimento ceroso branco-calcário/creme
            angle = self._py_rng.uniform(0, 180)
            center = (px, py)
            axes = (w_px // 2, h_px // 2)

            # Corpo branco ceroso: [230, 240, 245]
            body_color = (
                self._py_rng.randint(220, 245),
                self._py_rng.randint(235, 250),
                self._py_rng.randint(240, 255)
            )
            cv2.ellipse(canvas, center, axes, angle, 0, 360, body_color, -1)

            # Desenha filamentos periféricos (filamentos cerosos laterais característicos)
            for _ in range(6):
                filament_len = self._py_rng.randint(3, 7)
                fx = int(px + (w_px // 2 + filament_len) * math.cos(math.radians(self._py_rng.uniform(0, 360))))
                fy = int(py + (h_px // 2 + filament_len) * math.sin(math.radians(self._py_rng.uniform(0, 360))))
                cv2.line(canvas, (px, py), (fx, fy), (240, 250, 255), 1)

            # Calcula a bounding box justa exata da elipse rotacionada com margem para os filamentos de cera
            rad = math.radians(angle)
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            a = w_px / 2.0
            b = h_px / 2.0
            half_w = math.sqrt((a * cos_a) ** 2 + (b * sin_a) ** 2) + 2.0
            half_h = math.sqrt((a * sin_a) ** 2 + (b * cos_a) ** 2) + 2.0

            xmin = max(0.0, px - half_w)
            ymin = max(0.0, py - half_h)
            xmax = min(float(width), px + half_w)
            ymax = min(float(height), py + half_h)

            bbox = BoundingBox(xmin=round(xmin, 1), ymin=round(ymin, 1), xmax=round(xmax, 1), ymax=round(ymax, 1))
            detections.append(
                Detection(
                    bbox=bbox,
                    class_id=cid,
                    class_name=cname,
                    confidence=1.0
                )
            )

        sample = LeafSample(
            sample_id=sample_id,
            plant_id=plant_id,
            treatment=treatment,
            spad_reading=spad_value,
            image_shape=(height, width, 3),
            ground_truth=detections,
            metadata={
                "n_pests": n_pests,
                "sensor": "Galaxy_S25_SPAD502",
                "biological_target": "Planococcus citri (Risso, 1813)"
            }
        )

        return canvas, sample

