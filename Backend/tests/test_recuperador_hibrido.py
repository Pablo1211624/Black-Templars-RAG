"""Pruebas de fusión, seguridad documental y recuperación híbrida SIN modelo de pago."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import pytest

from app.Recuperacion.IndiceChromaLocal import HuellaVista
from app.Recuperacion.RecuperadorHibrido import FusionarRankingsRRF, RecuperadorHibrido


def _vista():
    return {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'a', 'texto_embedding': 'COHERENCY models distance rule',
         'texto_original_limpio': 'COHERENCY distance rule is two inches',
         'metadata': {'documento': 'core.pdf', 'pagina': 1, 'seleccion_predeterminada': True},
         'procedencia_chunks': ['raw1']},
        {'id': 'b', 'texto_embedding': 'BATTLE SHOCK affects units',
         'texto_original_limpio': 'BATTLE SHOCK cannot target this unit',
         'metadata': {'documento': 'core.pdf', 'pagina': 2, 'seleccion_predeterminada': True}},
        {'id': 'hist', 'texto_embedding': 'COHERENCY model 2025 historical points',
         'texto_original_limpio': 'Historical points 2025',
         'metadata': {'documento': 'history.pdf', 'pagina': 4, 'seleccion_predeterminada': False}},
    ]}


class _Coleccion:
    def __init__(self, vista):
        self.metadata = {'modelo': 'model-local', 'huella_vista': HuellaVista(vista), 'estado': 'listo'}
        self.n = len(vista['Chunks'])

    def count(self):
        return self.n


def _armar(monkeypatch, *, ids=('b', 'a'), candidatos=5):
    vista = _vista()
    coleccion = _Coleccion(vista)
    emb = SimpleNamespace(nombre='model-local')
    import app.Recuperacion.RecuperadorHibrido as mod

    def fake(consulta, *, embeddings, coleccion, ambito, k):
        return [{'id': x} for x in ids]

    monkeypatch.setattr(mod, 'BuscarEvidencias', fake)
    return RecuperadorHibrido(vista, coleccion=coleccion, embeddings=emb, candidatos=candidatos)


def test_rrf_coincidencia_dos_metodos_primero():
    r = FusionarRankingsRRF(['a', 'b'], ['b', 'a'])
    assert [x['id'] for x in r] == ['a', 'b']
    assert r[0]['posicion_vectorial'] == 1
    assert r[0]['posicion_bm25'] == 2


def test_rrf_union_desde_ambas_fuentes():
    r = FusionarRankingsRRF(['a'], ['b'])
    assert {x['id'] for x in r} == {'a', 'b'}


def test_rrf_favorece_concidencias():
    r = FusionarRankingsRRF(['a', 'b', 'c'], ['d', 'b', 'e'])
    assert r[0]['id'] == 'b'


def test_rrf_ponderacion():
    assert FusionarRankingsRRF(['a'], ['b'], peso_vectorial=2)[0]['id'] == 'a'
    assert FusionarRankingsRRF(['a'], ['b'], peso_lexico=2)[0]['id'] == 'b'


def test_rrf_truncamiento_y_empty():
    assert len(FusionarRankingsRRF(['a', 'b'], ['c'], k=1)) == 1
    assert FusionarRankingsRRF([], []) == []


@pytest.mark.parametrize('vec,lex', [(['a', 'a'], []), ([], ['b', 'b']), ([''], []), (['a', 2], []), ('a', [])])
def test_rrf_rechaza_listas_invalidas(vec, lex):
    with pytest.raises(ValueError):
        FusionarRankingsRRF(vec, lex)


@pytest.mark.parametrize('kwargs', [{'k': 0}, {'k': True}, {'constante': 0}, {'constante': 1.2},
                                     {'peso_lexico': 0}, {'peso_lexico': float('nan')},
                                     {'peso_vectorial': float('inf')}, {'peso_vectorial': True}])
def test_rrf_rechaza_parametros_invalidos(kwargs):
    with pytest.raises(ValueError):
        FusionarRankingsRRF(['a'], ['b'], **kwargs)


def test_rrf_no_modifica_fuentes():
    a, b = ['a', 'b'], ['b', 'c']
    originales = deepcopy((a, b))
    FusionarRankingsRRF(a, b)
    assert (a, b) == originales


def test_rechaza_modelo_distinto():
    v = _vista()
    c = _Coleccion(v)
    with pytest.raises(ValueError, match='Índice'):
        RecuperadorHibrido(v, coleccion=c, embeddings=SimpleNamespace(nombre='otro'))


def test_rechaza_huella_diferente():
    v = _vista()
    c = _Coleccion(v)
    v['Chunks'][0]['texto_embedding'] = 'OTRO CORPUS'
    with pytest.raises(ValueError, match='Índice'):
        RecuperadorHibrido(v, coleccion=c, embeddings=SimpleNamespace(nombre='model-local'))


def test_rechaza_estado_incompleto():
    v = _vista()
    c = _Coleccion(v)
    c.metadata['estado'] = 'en_proceso'
    with pytest.raises(ValueError, match='Índice'):
        RecuperadorHibrido(v, coleccion=c, embeddings=SimpleNamespace(nombre='model-local'))


def test_rechaza_cuenta_diferente():
    v = _vista()
    c = _Coleccion(v)
    c.n = 0
    with pytest.raises(ValueError, match='Índice'):
        RecuperadorHibrido(v, coleccion=c, embeddings=SimpleNamespace(nombre='model-local'))


@pytest.mark.parametrize('candidatos', [4, 101, 0, True])
def test_rechaza_candidatos_invalidos(candidatos):
    v = _vista()
    with pytest.raises(ValueError):
        RecuperadorHibrido(v, coleccion=_Coleccion(v),
                           embeddings=SimpleNamespace(nombre='model-local'), candidatos=candidatos)


def test_busqueda_retorna_metadatos_y_texto_original(monkeypatch):
    r = _armar(monkeypatch)
    resultado = r.buscar('coherency distance', k=2)
    assert resultado[0]['metadata']['documento'] == 'core.pdf'
    assert resultado[0]['texto'] == 'COHERENCY distance rule is two inches'
    assert 'puntaje_rrf' in resultado[0]
    assert 'posicion_bm25' in resultado[0]
    assert resultado[0]['procedencia_chunks'] == ['raw1']


def test_busqueda_ambito_predeterminado_no_incluye_historicos(monkeypatch):
    r = _armar(monkeypatch, ids=('a',))
    assert 'hist' not in [x['id'] for x in r.buscar('coherency')]


def test_busqueda_explicita_admite_historicos(monkeypatch):
    r = _armar(monkeypatch, ids=('hist',))
    assert 'hist' in [x['id'] for x in r.buscar('2025 historical', ambito='explicito')]


def test_corta_si_chroma_filtra_mal_historicos(monkeypatch):
    r = _armar(monkeypatch, ids=('hist',))
    with pytest.raises(ValueError, match='ámbito'):
        r.buscar('coherency', ambito='predeterminado')


def test_corta_si_chroma_devuelve_id_extrano(monkeypatch):
    r = _armar(monkeypatch, ids=('desconocido',))
    with pytest.raises(ValueError, match='ajeno'):
        r.buscar('coherency')


@pytest.mark.parametrize('kwargs', [
    {'consulta': ''}, {'consulta': '  '}, {'consulta': 1},
    {'consulta': 'hola', 'ambito': 'otro'},
    {'consulta': 'hola', 'k': 0}, {'consulta': 'hola', 'k': 6},
    {'consulta': 'hola', 'k': True}
])
def test_busqueda_rechaza_parametros_invalidos(monkeypatch, kwargs):
    r = _armar(monkeypatch)
    with pytest.raises(ValueError):
        r.buscar(**kwargs)


def test_busqueda_no_modifica_vista(monkeypatch):
    v = _vista()
    copia = deepcopy(v)
    c = _Coleccion(v)
    r = RecuperadorHibrido(v, coleccion=c, embeddings=SimpleNamespace(nombre='model-local'))
    import app.Recuperacion.RecuperadorHibrido as mod
    monkeypatch.setattr(mod, 'BuscarEvidencias', lambda *args, **kwargs: [{'id': 'a'}])
    r.buscar('coherency')
    assert v == copia
