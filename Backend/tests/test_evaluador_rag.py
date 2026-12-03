"""Tests del benchmark RAG: evidencias, métricas, ámbito y control de escritura."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from app.Procesamiento.EvaluadorRecuperacionRAG import (
    BuscadorLexico, EvaluarRecuperacion, GuardarEvaluacion,
    ResolverBanco, _metricas, _normalizar,
)


def _chunk(ident: str, documento: str, pagina: int, contenido: str,
           predeterminado: bool = True) -> dict:
    return {'id': ident, 'texto_embedding': contenido,
            'texto_original_limpio': contenido,
            'metadata': {'documento': documento, 'pagina': pagina,
                         'seleccion_predeterminada': predeterminado}}


def _vista(*chunks: dict) -> dict:
    return {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': list(chunks)}


def _caso(ambito='predeterminado', evidencias=None, ident='t1'):
    return {'id': ident,
            'pregunta_es': '¿Cómo se mueve la unidad?',
            'consulta_en': 'how unit moves',
            'respuesta_referencia': 'Se mueve según la regla documentada.',
            'ambito_consulta': ambito,
            'evidencias': evidencias or [{'documento': 'rules.pdf', 'pagina': 1,
                                          'anclas': ['unit moves']}], }


def _banco(*casos):
    return {'Esquema': 'wh40k.banco.recuperacion.v1', 'Casos': list(casos)}


@pytest.fixture(scope='module')
def reales():
    raiz = Path(__file__).resolve().parents[1]
    vista = json.loads((raiz / 'preprocesos' / 'VistaRecuperacionRAG.json').read_text(encoding='utf-8'))
    banco = json.loads((raiz / 'evaluacion' / 'BancoPreguntasRAG.json').read_text(encoding='utf-8'))
    return vista, banco, ResolverBanco(vista, banco)


def _ids_del_banco_actual() -> list[str]:
    """Parametrizar según las preguntas activas, no según un banco antiguo de 26."""
    banco_path=Path(__file__).resolve().parents[1] / 'evaluacion' / 'BancoPreguntasRAG.json'
    if not banco_path.is_file():
        return []
    banco=json.loads(banco_path.read_text(encoding='utf-8'))
    return [c['id'] for c in banco['Casos']]


IDS = _ids_del_banco_actual()

@pytest.mark.parametrize('ident', IDS)
def test_evidencia_real_en_documento_y_pagina(ident, reales):
    vista, _, casos = reales
    indice = {c['id']: c for c in vista['Chunks']}
    caso = next(c for c in casos if c['id'] == ident)
    assert caso['respuesta_referencia']
    for evidencia in caso['_evidencias_resueltas']:
        assert evidencia['ids_aceptados']
        for chunk_id in evidencia['ids_aceptados']:
            c = indice[chunk_id]
            assert c['metadata']['documento'] == evidencia['documento']
            assert c['metadata']['pagina'] == evidencia['pagina']
            assert all(_normalizar(a) in _normalizar(c['texto_original_limpio'])
                       for a in evidencia['anclas'])


def test_banco_real_tiene_evidencias_y_casos_validos(reales):
    vista, banco, casos = reales
    assert len(vista['Chunks']) > 0
    assert len(casos) == len(banco['Casos'])
    assert len({c['id'] for c in casos}) == len(casos)
    assert len({e['documento'] for c in casos for e in c['evidencias']}) >= 2
    assert sum(len(c['evidencias']) > 1 for c in casos) >= 1
    assert all(c['ambito_consulta'] in ('predeterminado', 'explicito') for c in casos)


def test_no_se_mezclan_fuentes_historicas_con_preguntas_generales(reales):
    vista, _, _ = reales
    b = BuscadorLexico(vista)
    pred = b.buscar('munitorum 2025 battle sisters squad 10 models 105 pts', k=10)
    assert all(next(x for x in vista['Chunks'] if x['id'] == i)['metadata']['seleccion_predeterminada']
               for i in pred)
    hist = b.buscar('munitorum 2025 battle sisters squad 10 models 105 pts',
                    ambito='explicito', k=10)
    assert any('munitorum' in next(x for x in vista['Chunks'] if x['id'] == i)['metadata']['documento']
               for i in hist)


def test_normaliza_tildes_y_espacios():
    assert _normalizar('  COHERÉNCIA\n  de   UNIDAD  ') == 'coherencia de unidad'


def test_rechaza_banco_que_inventa_evidencia():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'The unit moves 3 inches.'))
    b = _banco(_caso(evidencias=[{'documento': 'rules.pdf', 'pagina': 1, 'anclas': ['Fuego invisíble']}]))
    with pytest.raises(ValueError, match='NO encontrada'):
        ResolverBanco(v, b)


def test_rechaza_pagina_equivocada():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    b = _banco(_caso(evidencias=[{'documento': 'rules.pdf', 'pagina': 2, 'anclas': ['unit moves']}]))
    with pytest.raises(ValueError, match='NO encontrada'):
        ResolverBanco(v, b)


def test_rechaza_ambito_incorrecto_para_evidencia_historica():
    v = _vista(_chunk('hist', 'rules.pdf', 1, 'unit moves', False))
    with pytest.raises(ValueError, match='excluida'):
        ResolverBanco(v, _banco(_caso()))


def test_acepta_evidencia_historica_si_se_solicita_explicita():
    v = _vista(_chunk('hist', 'rules.pdf', 1, 'unit moves', False))
    res = ResolverBanco(v, _banco(_caso(ambito='explicito')))
    assert res[0]['_evidencias_resueltas'][0]['ids_aceptados'] == ['hist']


def test_rechaza_chunk_duplicado():
    with pytest.raises(ValueError, match='duplicados'):
        BuscadorLexico(_vista(_chunk('a', 'x', 1, 'aaa'), _chunk('a', 'x', 1, 'bbb')))


def test_rechaza_caso_duplicado():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    with pytest.raises(ValueError, match='duplicado'):
        ResolverBanco(v, _banco(_caso(), _caso()))


def test_rechaza_banco_sin_respuesta_referencia():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    b = _banco(_caso())
    del b['Casos'][0]['respuesta_referencia']
    with pytest.raises(ValueError, match='preguntas'):
        ResolverBanco(v, b)


def test_buscador_lexico_es_determinista_y_ordenado():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves and moves again'),
               _chunk('b', 'rules.pdf', 2, 'other kind of rule'))
    buscador = BuscadorLexico(v)
    assert buscador.buscar('unit moves') == ['a']
    assert buscador.buscar('unit moves') == buscador.buscar('unit moves')


def test_evalua_hit_y_mrr_sin_generar_respuestas():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'),
               _chunk('b', 'rules.pdf', 2, 'other equipment'))
    resultado = EvaluarRecuperacion(v, _banco(_caso()), idioma='en')
    r = resultado['Resultados']['en']['Resumen']
    assert r['HitCualquierEvidencia@5'] == 1
    assert r['MRR@5'] == 1
    assert resultado['EvaluaRespuestasLLM'] is False
    assert resultado['GeneraEmbeddings'] is False


def test_cobertura_multi_fuente_exige_todas_las_evidencias():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'),
               _chunk('b', 'other.pdf', 1, 'other restriction'))
    b = _banco(_caso(evidencias=[{'documento': 'rules.pdf', 'pagina': 1, 'anclas': ['unit moves']},
                                    {'documento': 'other.pdf', 'pagina': 1, 'anclas': ['other restriction']}]))
    resultado = EvaluarRecuperacion(v, b, idioma='en', resultados_externos={
        'Esquema':'wh40k.rankings.externos.v1', 'Resultados':{'t1':{'en':['a']}}})
    c = resultado['Resultados']['en']['Casos'][0]
    assert c['hit_any_k'] is True
    assert c['hit_all_k'] is False
    assert c['coverage_k'] == 0.5


def test_ranking_externo_completo():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'),
               _chunk('b', 'rules.pdf', 2, 'other equipment'))
    resultado = EvaluarRecuperacion(v, _banco(_caso()), idioma='es', resultados_externos={
        'Esquema':'wh40k.rankings.externos.v1', 'Resultados':{'t1':{'es':['b','a']}}})
    assert resultado['Resultados']['es']['Resumen']['MRR@5'] == 0.5
    assert resultado['RankingExterno'] is True


def test_ranking_externo_rechaza_id_inventado():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    externo = {'Esquema':'wh40k.rankings.externos.v1', 'Resultados':{'t1':{'es':['inexistente']}}}
    with pytest.raises(ValueError, match='inexistentes'):
        EvaluarRecuperacion(v, _banco(_caso()), idioma='es', resultados_externos=externo)


def test_ranking_externo_rechaza_id_duplicado():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    externo = {'Esquema':'wh40k.rankings.externos.v1', 'Resultados':{'t1':{'es':['a', 'a']}}}
    with pytest.raises(ValueError, match='repetidos'):
        EvaluarRecuperacion(v, _banco(_caso()), idioma='es', resultados_externos=externo)


def test_ranking_externo_no_puede_filtrar_historicos_en_default():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'),
               _chunk('h', 'old.pdf', 1, 'unit moves', False))
    externo = {'Esquema':'wh40k.rankings.externos.v1', 'Resultados':{'t1':{'es':['h']}}}
    with pytest.raises(ValueError, match='ámbito'):
        EvaluarRecuperacion(v, _banco(_caso()), idioma='es', resultados_externos=externo)


def test_entrada_no_se_modifica():
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    b = _banco(_caso())
    copia_v = deepcopy(v)
    copia_b = deepcopy(b)
    EvaluarRecuperacion(v, b, idioma='ambos')
    assert v == copia_v and b == copia_b


@pytest.mark.parametrize('k,idioma', [(0,'es'),(101,'en'),(5,'fr')])
def test_valida_parametros(k, idioma):
    v = _vista(_chunk('a', 'rules.pdf', 1, 'unit moves'))
    with pytest.raises(ValueError):
        EvaluarRecuperacion(v, _banco(_caso()), k=k, idioma=idioma)


def test_reporte_solo_dentro_de_proyecto(tmp_path):
    exterior = tmp_path.parent / 'out.json'
    with pytest.raises(ValueError, match='dentro del proyecto'):
        GuardarEvaluacion({'prueba': True}, ruta=exterior, proyecto=tmp_path)


def test_guardado_atomico_y_presupuesto(tmp_path):
    destino = tmp_path / 'Backend' / 'preprocesos' / 'EvaluacionRecuperacionRAG.json'
    limite = 10000
    peso = GuardarEvaluacion({'prueba': True}, ruta=destino, proyecto=tmp_path, limite_bytes=limite)
    assert json.loads(destino.read_text()) == {'prueba': True}
    assert peso['TotalBytes'] < limite
    anterior = destino.read_bytes()
    with pytest.raises(RuntimeError, match='Presupuesto'):
        GuardarEvaluacion({'x': 'z' * limite}, ruta=destino, proyecto=tmp_path, limite_bytes=limite)
    assert destino.read_bytes() == anterior


def test_metricas_vacias_son_cero():
    assert _metricas([], 5)['Casos'] == 0


def test_reporte_real_espanol_e_ingles_con_evidencia(reales):
    v, b, _ = reales
    r = EvaluarRecuperacion(v, b, idioma='ambos')
    assert set(r['Resultados']) == {'es','en'}
    assert r['DocumentosEnVista'] == len({c['metadata']['documento'] for c in v['Chunks']})
    assert r['TotalCasos'] == len(b['Casos'])
    assert r['Metodo'] == 'BM25_lexico'
    assert r['Resultados']['es']['Resumen']['Casos'] == len(b['Casos'])
    assert r['Resultados']['en']['Resumen']['Casos'] == len(b['Casos'])
    # Los resultados se miden, NO se impone un rendimiento numérico artificial.
    for lang in ('es','en'):
        assert len(r['Resultados'][lang]['Casos']) == len(b['Casos'])
