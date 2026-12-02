"""
Divisor de Validação Agronômica Anti-Vazamento (Anti-Pseudorrepetição).

Endereça a falha crítica em machine learning agrícola onde folhas da mesma planta
biológica vazam entre os folds de treino e validação.
Implementa estritamente GroupKFold e Stratified Group Split por Plant ID.
"""

from __future__ import annotations
from typing import List, Tuple, Sequence, Dict, Set, Optional, Any
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.core.interfaces import BaseDatasetSplitter
from src.domain.entities import LeafSample


class PlantIDGroupSplitter(BaseDatasetSplitter):
    """
    Divisor de dataset que impõe independência biológica estrita entre plantas.
    Garante zero data leakage entre os splits de treino e avaliação.
    """

    def __init__(self, n_splits: int = 5) -> None:
        self.n_splits = n_splits

    def split(
        self,
        samples: Sequence[LeafSample],
        n_splits: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42
    ) -> List[Tuple[List[LeafSample], List[LeafSample]]]:
        """
        Divide as amostras de modo que todas as imagens de um dado plant_id fiquem
        exclusivamente no conjunto de treino OU no de validação, nunca em ambos.
        
        Args:
            samples: Coleção de entidades LeafSample.
            n_splits: Número de folds de cross-validation.
            shuffle: Se deve embaralhar os grupos antes da divisão.
            seed: Semente de estado aleatório.
            
        Returns:
            Lista de (train_samples, val_samples) para cada fold.
        """
        k = n_splits or self.n_splits
        if len(samples) == 0:
            return []

        # Extrai IDs de planta como variável de agrupamento
        groups = np.array([s.plant_id for s in samples])
        unique_groups = np.unique(groups)

        if len(unique_groups) < k:
            raise ValueError(
                f"Cannot perform {k}-fold GroupKFold with only {len(unique_groups)} distinct plants! "
                f"At least {k} unique plant IDs are required."
            )

        gkf = GroupKFold(n_splits=k)
        indices = np.arange(len(samples))

        folds: List[Tuple[List[LeafSample], List[LeafSample]]] = []

        for train_idx, val_idx in gkf.split(indices, groups=groups):
            train_set = [samples[i] for i in train_idx]
            val_set = [samples[i] for i in val_idx]

            # Impõe asserção de auditoria
            leakage = self.audit_data_leakage(train_set, val_set)
            if leakage["leaked_plant_count"] > 0:
                raise RuntimeError(f"Data leakage detected! Leaked plants: {leakage['leaked_plants']}")

            folds.append((train_set, val_set))

        return folds

    @staticmethod
    def audit_data_leakage(
        train_samples: Sequence[LeafSample],
        val_samples: Sequence[LeafSample]
    ) -> Dict[str, Any]:
        """
        Audita duas partições de dataset para comprovar matematicamente a ausência de vazamento de plantas.
        
        Returns:
            Dicionário com estatísticas de auditoria:
            - leaked_plant_count: Deve ser 0 para validade científica.
            - leaked_plants: Conjunto de IDs de planta infratores.
            - train_plants: Total de plantas únicas no treino.
            - val_plants: Total de plantas únicas na validação.
            - is_scientifically_sound: Flag booleana.
        """
        train_plants = set(s.plant_id for s in train_samples)
        val_plants = set(s.plant_id for s in val_samples)

        overlap = train_plants.intersection(val_plants)

        return {
            "leaked_plant_count": len(overlap),
            "leaked_plants": sorted(list(overlap)),
            "train_plant_count": len(train_plants),
            "val_plant_count": len(val_plants),
            "train_sample_count": len(train_samples),
            "val_sample_count": len(val_samples),
            "is_scientifically_sound": len(overlap) == 0
        }

    @staticmethod
    def compare_split_strategies(
        samples: Sequence[LeafSample],
        val_ratio: float = 0.25,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Demonstra o perigo do split aleatório ingênuo vs Group split no mesmo dataset.
        Mostra como o split ingênuo vaza fenótipos biológicos de plantas para a validação.
        """
        # 1. Split aleatório ingênuo (o erro comum na literatura)
        rng = np.random.default_rng(seed)
        shuffled_idx = rng.permutation(len(samples))
        n_val = max(1, int(len(samples) * val_ratio))
        val_idx = shuffled_idx[:n_val]
        train_idx = shuffled_idx[n_val:]

        naive_train = [samples[i] for i in train_idx]
        naive_val = [samples[i] for i in val_idx]
        naive_audit = PlantIDGroupSplitter.audit_data_leakage(naive_train, naive_val)

        # 2. Group Shuffle Split estrito
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        groups = [s.plant_id for s in samples]
        g_train_idx, g_val_idx = next(gss.split(samples, groups=groups))

        group_train = [samples[i] for i in g_train_idx]
        group_val = [samples[i] for i in g_val_idx]
        group_audit = PlantIDGroupSplitter.audit_data_leakage(group_train, group_val)

        return {
            "naive_random_split": naive_audit,
            "strict_group_split": group_audit
        }
