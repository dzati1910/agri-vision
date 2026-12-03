"""
Detector ONNX Runtime de Produção para Deploy em Borda (Edge).

Implementa preparação de tensor zero-copy, letterboxing, decodificação de inferência em NumPy puro
e pós-processamento NMS vetorizado sem dependências de PyTorch em runtime.

Conexão com Arquitetura C:
- Mapeamento direto para a C API: tensores OrtSession, OrtMemoryInfo e OrtValue.
- Buffers de memória contíguos (np.ascontiguousarray) evitam realocações de memória.
"""

from __future__ import annotations
from typing import List, Sequence, Tuple, Optional, Dict
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort

from src.core.interfaces import BaseDetector
from src.domain.entities import BoundingBox, Detection
from src.core.nms import apply_nms


class ONNXDetector(BaseDetector):
    """
    Detector de borda ultraleve executando grafos ONNX via ONNX Runtime.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        input_size: Tuple[int, int] = (640, 640),
        class_mapping: Optional[Dict[int, str]] = None,
        providers: Optional[List[str]] = None
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.input_size = input_size
        self._class_mapping = class_mapping or {
            0: "planococcus_citri_nymph",
            1: "planococcus_citri_adult",
            2: "planococcus_citri_ovisac"
        }

        # Inicializa a sessão do ONNX Runtime
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

        # Detecta capacidade de batch dinâmico a partir do shape da primeira entrada
        first_input = self.session.get_inputs()[0]
        batch_dim = first_input.shape[0] if (first_input.shape and len(first_input.shape) > 0) else None
        self.has_dynamic_batch = isinstance(batch_dim, str) or batch_dim is None or (isinstance(batch_dim, int) and batch_dim <= 0)

    @property
    def model_name(self) -> str:
        return f"ONNX({Path(self.onnx_path).name})"

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Redimensiona com letterbox e normaliza para float32 [0.0, 1.0] NCHW.
        Trata imagens grayscale 2D (H, W), 4 canais BGRA/RGBA e 3 canais BGR.
        
        Returns:
            Tupla (tensor_nchw, scale_ratio, (pad_left, pad_top))
        """
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("Input image cannot be None or empty")

        target_w, target_h = self.input_size

        if image.ndim == 2:
            proc_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3:
            channels = image.shape[2]
            if channels == 1:
                proc_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif channels == 4:
                proc_img = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif channels == 3:
                proc_img = image
            else:
                raise ValueError(f"Unsupported number of image channels: {channels}")
        else:
            raise ValueError(f"Unsupported image dimensions: ndim={image.ndim}")

        h, w = proc_img.shape[:2]

        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(proc_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Cria canvas com padding
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        pad_left = pad_w // 2
        pad_top = pad_h // 2

        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

        # BGR -> RGB, HWC -> CHW, [0, 255] -> [0.0, 1.0]
        # Layout de memória: buffer de memória C-contíguo para OrtValue
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        transposed = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        tensor = np.expand_dims(transposed, axis=0)

        return tensor, scale, (pad_left, pad_top)

    def predict(self, image: np.ndarray, conf_threshold: float = 0.25) -> List[Detection]:
        """
        Executa inferência pela sessão ONNX e decodifica as boxes de saída.
        """
        if image is None or image.size == 0:
            return []

        orig_h, orig_w = image.shape[:2]
        tensor, scale, (pad_left, pad_top) = self._preprocess(image)

        # Executa inferência ONNX
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        raw_output = outputs[0]  # Shape: (1, 4 + num_classes, num_anchors) ou (1, num_anchors, 4 + num_classes)

        # Normaliza shape para (num_anchors, 4 + num_classes)
        if raw_output.shape[1] < raw_output.shape[2]:
            # (1, 7, 8400) -> (8400, 7)
            preds = raw_output[0].T
        else:
            preds = raw_output[0]

        # No formato YOLO: colunas 0..3 são cx, cy, w, h
        cx = preds[:, 0]
        cy = preds[:, 1]
        w = preds[:, 2]
        h = preds[:, 3]

        # Scores de classe: colunas 4..
        class_scores = preds[:, 4:]
        max_scores = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)

        # Máscara de filtro por confiança
        valid_mask = max_scores >= conf_threshold
        if not np.any(valid_mask):
            return []

        cx = cx[valid_mask]
        cy = cy[valid_mask]
        w = w[valid_mask]
        h = h[valid_mask]
        scores = max_scores[valid_mask]
        cids = class_ids[valid_mask]

        # Transforma do espaço letterbox de volta para o espaço da imagem original
        x1_raw = (cx - w / 2.0 - pad_left) / scale
        y1_raw = (cy - h / 2.0 - pad_top) / scale
        x2_raw = (cx + w / 2.0 - pad_left) / scale
        y2_raw = (cy + h / 2.0 - pad_top) / scale

        # Garante ordenação min/max e recorta nos limites da imagem original
        x1 = np.clip(np.minimum(x1_raw, x2_raw), 0, orig_w)
        y1 = np.clip(np.minimum(y1_raw, y2_raw), 0, orig_h)
        x2 = np.clip(np.maximum(x1_raw, x2_raw), 0, orig_w)
        y2 = np.clip(np.maximum(y1_raw, y2_raw), 0, orig_h)

        candidates: List[Detection] = []
        for i in range(len(scores)):
            if x2[i] <= x1[i] or y2[i] <= y1[i]:
                continue
            cid = int(cids[i])
            cname = self._class_mapping.get(cid, f"class_{cid}")
            bbox = BoundingBox(
                xmin=float(x1[i]),
                ymin=float(y1[i]),
                xmax=float(x2[i]),
                ymax=float(y2[i])
            )
            candidates.append(
                Detection(
                    bbox=bbox,
                    class_id=cid,
                    class_name=cname,
                    confidence=float(scores[i])
                )
            )

        # Pós-processamento com NMS
        return apply_nms(candidates, iou_threshold=0.45)

    def predict_batch(self, images: Sequence[np.ndarray], conf_threshold: float = 0.25) -> List[List[Detection]]:
        """
        Executa inferência ONNX em lote empilhando todos os tiles pré-processados em um
        único tensor (N, 3, H, W), realizando uma única chamada session.run e depois
        demultiplexando as detecções por imagem. Reduz o overhead em Python vs predict() serial.
        Faz fallback para sequencial se alguma imagem for inválida.
        """
        if len(images) == 0:
            return []

        # Se o modelo suporta apenas batch estático (ex.: batch=1) e images > 1, faz fallback seguro para sequencial
        if not self.has_dynamic_batch and len(images) > 1:
            return [self.predict(img, conf_threshold=conf_threshold) for img in images]

        valid_images = [img for img in images if img is not None and getattr(img, "size", 0) > 0]
        if len(valid_images) != len(images):
            # Fallback: processa cada uma individualmente (lida com None/vazia com segurança)
            return [self.predict(img, conf_threshold=conf_threshold) for img in images]

        n = len(images)
        tensors = []
        scales = []
        pads = []
        orig_shapes = []

        for img in images:
            tensor, scale, (pad_left, pad_top) = self._preprocess(img)
            tensors.append(tensor)       # (1, 3, H, W)
            scales.append(scale)
            pads.append((pad_left, pad_top))
            orig_shapes.append(img.shape[:2])

        # Empilha em um batch (N, 3, H, W)
        batch_tensor = np.concatenate(tensors, axis=0)

        # Chamada única de inferência ONNX para todo o batch (com fallback defensivo)
        try:
            outputs = self.session.run(self.output_names, {self.input_name: batch_tensor})
        except Exception:
            return [self.predict(img, conf_threshold=conf_threshold) for img in images]

        # Shape de raw_output: (N, 4+num_classes, num_anchors) ou (N, num_anchors, 4+num_classes)
        raw_batch = outputs[0]

        all_detections: List[List[Detection]] = []

        for img_idx in range(n):
            raw_output = raw_batch[img_idx : img_idx + 1]   # (1, ...)
            orig_h, orig_w = orig_shapes[img_idx]
            scale = scales[img_idx]
            pad_left, pad_top = pads[img_idx]

            if raw_output.shape[1] < raw_output.shape[2]:
                preds = raw_output[0].T
            else:
                preds = raw_output[0]

            cx = preds[:, 0]
            cy = preds[:, 1]
            w = preds[:, 2]
            h = preds[:, 3]
            class_scores = preds[:, 4:]
            max_scores = np.max(class_scores, axis=1)
            class_ids = np.argmax(class_scores, axis=1)

            valid_mask = max_scores >= conf_threshold
            if not np.any(valid_mask):
                all_detections.append([])
                continue

            cx = cx[valid_mask]
            cy = cy[valid_mask]
            w = w[valid_mask]
            h = h[valid_mask]
            scores = max_scores[valid_mask]
            cids = class_ids[valid_mask]

            x1_raw = (cx - w / 2.0 - pad_left) / scale
            y1_raw = (cy - h / 2.0 - pad_top) / scale
            x2_raw = (cx + w / 2.0 - pad_left) / scale
            y2_raw = (cy + h / 2.0 - pad_top) / scale

            x1 = np.clip(np.minimum(x1_raw, x2_raw), 0, orig_w)
            y1 = np.clip(np.minimum(y1_raw, y2_raw), 0, orig_h)
            x2 = np.clip(np.maximum(x1_raw, x2_raw), 0, orig_w)
            y2 = np.clip(np.maximum(y1_raw, y2_raw), 0, orig_h)

            candidates: List[Detection] = []
            for i in range(len(scores)):
                if x2[i] <= x1[i] or y2[i] <= y1[i]:
                    continue
                cid = int(cids[i])
                cname = self._class_mapping.get(cid, f"class_{cid}")
                bbox = BoundingBox(
                    xmin=float(x1[i]),
                    ymin=float(y1[i]),
                    xmax=float(x2[i]),
                    ymax=float(y2[i])
                )
                candidates.append(
                    Detection(
                        bbox=bbox,
                        class_id=cid,
                        class_name=cname,
                        confidence=float(scores[i])
                    )
                )

            all_detections.append(apply_nms(candidates, iou_threshold=0.45))

        return all_detections
