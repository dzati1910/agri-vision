"""
Profiler de Memória e Inspetor de Buffers para Análise em Baixo Nível.

Faz ponte entre o modelo de memória do NumPy no Python 3.13 e conceitos de ponteiros e layout de memória em C:
- Fatiamento com strides (aritmética de deslocamento char* sem malloc).
- Localidade de cache line C_CONTIGUOUS vs F_CONTIGUOUS.
- Compartilhamento de buffer (inspecionando array.base e __array_interface__).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np


@dataclass(frozen=True)
class BufferLayout:
    """Descritor detalhado de memória equivalente a um cabeçalho de array struct em C."""
    pointer_address: int
    total_bytes: int
    shape: Tuple[int, ...]
    strides_bytes: Tuple[int, ...]
    is_c_contiguous: bool
    is_fortran_contiguous: bool
    owns_memory: bool
    data_type: str


class MemoryProfiler:
    """Inspeciona buffers de memória de baixo nível de arrays de imagem e fatias."""

    @staticmethod
    def inspect_buffer(arr: np.ndarray) -> BufferLayout:
        """
        Extrai atributos brutos de memória de um array NumPy.
        Em C: struct PyArrayObject -> data, dimensions, strides, flags.
        """
        interface = arr.__array_interface__
        ptr = interface["data"][0]

        return BufferLayout(
            pointer_address=ptr,
            total_bytes=arr.nbytes,
            shape=arr.shape,
            strides_bytes=arr.strides,
            is_c_contiguous=arr.flags["C_CONTIGUOUS"],
            is_fortran_contiguous=arr.flags["F_CONTIGUOUS"],
            owns_memory=arr.flags["OWNDATA"],
            data_type=str(arr.dtype)
        )

    @staticmethod
    def verify_zero_copy_slice(original: np.ndarray, sliced: np.ndarray) -> bool:
        """
        Comprova se `sliced` é uma view de ponteiro zero-copy para o buffer de RAM de `original`.
        Se True, criar essa fatia envolveu 0 bytes de alocação na heap (malloc).
        """
        # O ponteiro base do array fatiado referencia o array original ou seu pai
        return sliced.base is original or (original.base is not None and sliced.base is original.base)

    @staticmethod
    def compute_memory_savings(
        image_shape: Tuple[int, int, int],
        num_tiles: int,
        tile_shape: Tuple[int, int, int]
    ) -> Dict[str, Any]:
        """
        Calcula a RAM economizada ao usar strided views em vez de copiar tiles na RAM.
        """
        bytes_per_pixel = 1  # uint8 = 1 byte
        h, w, c = image_shape
        th, tw, tc = tile_shape

        orig_mb = (h * w * c * bytes_per_pixel) / (1024 * 1024)
        naive_copied_tiles_mb = (num_tiles * th * tw * tc * bytes_per_pixel) / (1024 * 1024)
        view_metadata_bytes = num_tiles * 128  # ~128 bytes por cabeçalho PyArrayObject
        view_metadata_mb = view_metadata_bytes / (1024 * 1024)

        savings_ratio = (naive_copied_tiles_mb / max(view_metadata_mb, 1e-6))

        return {
            "original_image_mb": round(orig_mb, 2),
            "naive_malloc_tiles_mb": round(naive_copied_tiles_mb, 2),
            "zero_copy_views_mb": round(view_metadata_mb, 4),
            "ram_multiplication_avoided": round(naive_copied_tiles_mb / orig_mb, 2),
            "theoretical_savings_factor": round(savings_ratio, 1)
        }
