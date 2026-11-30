"""Benchmark fusionado, trazabilidad y detección de reportes incompatibles."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import pytest

from app.Procesamiento.EvaluadorRecuperacionRAG import EvaluarRecuperacion
from app.Recuperacion.IndiceChromaLocal import HuellaVista
from app.Recuperacion.EvaluacionHibridaRAG import EvaluarFusionReportes, EvaluarHibridoReal


def _datos():
    v = {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'a', 'texto_embedding': 'distance coherency 2', 'texto_original_limpio': 'Within 2 inches for coherency',
         'metadata': {'documento': 'core.pdf', 'pagina': 1, 'seleccion_predeterminada': True}},
        {'id': 'b', 'texto_embedding': 'shock unit cannot target', 'texto_original_limpio': 'You cannot target battle shocked unit',
         'metadata': {'documento': 'core.pdf', 'pagina': 2, 'seleccion_predeterminada': True}},
        {'id': 'hist', 'texto_embedding': 'historical 2025 prices', 'texto_original_limpio': 'Arco prices 2025 old',
         'metadata': {'documento': 'historical.pdf', 'pagina': 5, 'seleccion_predeterminada': False}},
    ]}
    b = {'Esquema': 'wh40k.banco.recuperacion.v1', 'Casos': [
        {'id': 'q1', 'pregunta_es': '¿Qué distancia de coherencia?', 'consulta_en': 'distance coherency 2',
         'ambito_consulta': 'predeterminado', 'respuesta_referencia': 'Dos pulgadas',
         'evidencias': [{'documento': 'core.pdf', 'pagina': 1, 'anclas': ['Within 2 inches']}]},
        {'id': 'q2', 'pregunta_es': '¿Qué decía el manual 2025?', 'consulta_en': 'historical 2025 prices',
         'ambito_consulta': 'explicito', 'respuesta_referencia': 'Precios históricos',
         'evidencias': [{'documento': 'historical.pdf', 'pagina': 5, 'anclas': ['Arco prices 2025']}]},
    ]}
    lex = EvaluarRecuperacion(v, b, k=5)
    ext = {'Esquema': 'wh40k.rankings.externos.v1', 'Resultados': {
        'q1': {'es': ['b', 'a'], 'en': ['a', 'b']},
        'q2': {'es': ['a', 'hist'], 'en': ['hist', 'a']},
    }}
    vector = EvaluarRecuperacion(v, b, k=5, resultados_externos=ext)
    c = {'Esquema': 'wh40k.evaluacion.chroma.v1', 'CorpusSHA256': HuellaVista(v),
         'Modelo': 'test-model', 'ResultadosRecuperacion': vector}
    return v, b, lex, c


def test_reportes_hibridos_con_evidencias():
    v, b, lex, chroma = _datos()
    r = EvaluarFusionReportes(v, b, lex, chroma)
    assert r['Modo'] == 'fusion_reportes_top5'
    assert r['Documentos'] == 2
    assert r['UsaGroq'] is False
    assert r['GeneraRespuestas'] is False
    assert len(r['Evaluacion']['Resultados']['es']['Casos']) == 2
    assert 'BM25' in r['Comparacion']['es']


def test_huella_de_corpus_verificada():
    v, b, lex, chroma = _datos()
    chroma['CorpusSHA256'] = '1234'
    with pytest.raises(ValueError, match='incompatible'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_documento_editado_bloquea_reportes():
    v, b, lex, chroma = _datos()
    v['Chunks'][0]['texto_embedding'] = 'CAMBIO'
    with pytest.raises(ValueError, match='incompatible'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_bm25_debe_ser_lexico():
    v, b, lex, chroma = _datos()
    lex['Metodo'] = 'falso'
    with pytest.raises(ValueError, match='incompatible'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_k_incompatible_bloqueado():
    v, b, lex, chroma = _datos()
    lex['K'] = 4
    with pytest.raises(ValueError, match='comparables'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_caso_faltante_bloqueado():
    v, b, lex, chroma = _datos()
    lex['Resultados']['es']['Casos'].pop()
    with pytest.raises(ValueError, match='Faltan'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_evidencia_incorrecta_bloqueada():
    v, b, lex, chroma = _datos()
    lex['Resultados']['es']['Casos'][0]['evidencias_esperadas'][0]['pagina'] = 999
    with pytest.raises(ValueError, match='Evidencias'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_fuente_historica_seleccionada_en_ambito_default_bloqueada():
    v, b, lex, chroma = _datos()
    lex['Resultados']['es']['Casos'][0]['rankings_ids'] = ['hist']
    with pytest.raises(ValueError, match='excluida'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_ranking_con_ids_extranos_bloqueado():
    v, b, lex, chroma = _datos()
    lex['Resultados']['es']['Casos'][0]['rankings_ids'] = ['otro']
    with pytest.raises(ValueError, match='corrupto'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_ranking_con_ids_repetidos_bloqueado():
    v, b, lex, chroma = _datos()
    lex['Resultados']['es']['Casos'][0]['rankings_ids'] = ['a', 'a']
    with pytest.raises(ValueError, match='corrupto'):
        EvaluarFusionReportes(v, b, lex, chroma)


def test_reportes_no_modificados():
    v, b, lex, chroma = _datos()
    original = deepcopy((v, b, lex, chroma))
    EvaluarFusionReportes(v, b, lex, chroma)
    assert (v, b, lex, chroma) == original


def test_hibrido_real_usa_preguntas_y_ambitos():
    v, b, lex, chroma = _datos()
    llamados = []

    class Buscador:
        candidatos = 20
        constante_rrf = 60
        peso_vectorial = 1.0
        peso_lexico = 1.0
        embeddings = SimpleNamespace(nombre='test-model')
        def buscar(self, consulta, *, ambito, k):
            llamados.append((consulta, ambito, k))
            return [{'id': 'hist' if ambito == 'explicito' else 'a'}]

    r = EvaluarHibridoReal(v, b, lex, chroma, buscador=Buscador())
    assert r['Modo'] == 'hibrido_real'
    assert len(llamados) == 4
    assert ('¿Qué decía el manual 2025?', 'explicito', 5) in llamados
    assert r['Evaluacion']['Resultados']['es']['Resumen']['HitTodasLasEvidencias@5'] == 1.0


def test_hibrido_real_filtra_fuente_fuera_de_ambito():
    v, b, lex, chroma = _datos()
    class Buscador:
        candidatos = 20
        constante_rrf = 60
        peso_vectorial = 1.0
        peso_lexico = 1.0
        embeddings = SimpleNamespace(nombre='test-model')
        def buscar(self, consulta, *, ambito, k):
            return [{'id': 'hist'}]
    with pytest.raises(ValueError, match='filtró incorrectamente'):
        EvaluarHibridoReal(v, b, lex, chroma, buscador=Buscador())
