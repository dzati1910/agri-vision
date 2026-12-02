"""
Testes unitários para o Agronomic Pest Analyzer e correlação SPAD-502.
"""

import pytest

from src.domain.entities import LeafSample
from src.pipeline.agronomic_analyzer import AgronomicPestAnalyzer


def test_severity_classification_levels():
    # Saudável
    diag_0 = AgronomicPestAnalyzer.evaluate_sample_severity(0, 48.0)
    assert "SÃO" in diag_0.level
    assert not diag_0.action_required

    # Leve
    diag_1 = AgronomicPestAnalyzer.evaluate_sample_severity(5, 43.0)
    assert "LEVE" in diag_1.level
    assert not diag_1.action_required

    # Moderada
    diag_2 = AgronomicPestAnalyzer.evaluate_sample_severity(20, 35.0)
    assert "MODERADA" in diag_2.level
    assert diag_2.action_required

    # Crítica
    diag_3 = AgronomicPestAnalyzer.evaluate_sample_severity(45, 25.0)
    assert "CRÍTICA" in diag_3.level
    assert diag_3.action_required


def test_agronomic_correlation_analysis():
    # Cria amostras sintéticas onde maior contagem de pragas se correlaciona com menor SPAD
    samples = [
        LeafSample(sample_id="S1", plant_id="P1", treatment="T0", spad_reading=48.0, image_shape=(100, 100, 3)),
        LeafSample(sample_id="S2", plant_id="P1", treatment="T1", spad_reading=42.0, image_shape=(100, 100, 3)),
        LeafSample(sample_id="S3", plant_id="P2", treatment="T2", spad_reading=34.0, image_shape=(100, 100, 3)),
        LeafSample(sample_id="S4", plant_id="P2", treatment="T3", spad_reading=26.0, image_shape=(100, 100, 3))
    ]
    # Contagens sintéticas de detecção: 0, 8, 20, 50
    preds = [[], [1] * 8, [1] * 20, [1] * 50]

    report = AgronomicPestAnalyzer.analyze_dataset_correlation(samples, predictions=preds)

    assert report.sample_count == 4
    # Pearson r deve ser fortemente negativo (mais pragas = menor clorofila)
    assert report.pearson_r < -0.90
    assert report.slope < 0.0
    assert report.r_squared > 0.85
    # p-value matematicamente válido em [0, 1] e estatisticamente significativo
    assert 0.0 <= report.p_value <= 1.0
    assert report.p_value < 0.05


def test_agronomic_correlation_mismatched_predictions_raises():
    samples = [
        LeafSample(sample_id="S1", plant_id="P1", treatment="T0", spad_reading=48.0, image_shape=(100, 100, 3)),
        LeafSample(sample_id="S2", plant_id="P1", treatment="T1", spad_reading=42.0, image_shape=(100, 100, 3)),
    ]
    # 3 listas de predição para 2 amostras
    mismatched_preds = [[], [], []]
    with pytest.raises(ValueError, match="Sample count mismatch"):
        AgronomicPestAnalyzer.analyze_dataset_correlation(samples, predictions=mismatched_preds)


def test_agronomic_correlation_zero_variance():
    # Leitura SPAD constante (variância zero em Y)
    samples = [
        LeafSample(sample_id="S1", plant_id="P1", treatment="T0", spad_reading=45.0, image_shape=(100, 100, 3)),
        LeafSample(sample_id="S2", plant_id="P1", treatment="T1", spad_reading=45.0, image_shape=(100, 100, 3)),
    ]
    report = AgronomicPestAnalyzer.analyze_dataset_correlation(samples)
    assert report.pearson_r == 0.0
    assert report.p_value == 1.0
    assert report.r_squared == 0.0
