import copy
import json
import pytest

from app.Recuperacion.IndiceChromaLocal import IndexarVista
from app.Recuperacion.EvaluacionChromaRAG import (
    CrearRankingsChroma, GenerarReporte, CompararConBM25, GuardarReporte,
)


class Modelo:
    nombre = 'modelo-prueba'
    def codificar(self, textos, *, lote=32):
        return [[0.6, 0.8] for _ in textos]


class Coleccion:
    def __init__(self, metadata):
        self.metadata = metadata
        self.filas = {}
    def count(self):
        return len(self.filas)
    def modify(self, metadata):
        self.metadata = metadata
    def upsert(self, *, ids, embeddings, documents, metadatas):
        self.filas.update({i: {'doc': d, 'meta': m} for i, d, m in zip(ids, documents, metadatas)})
    def query(self, *, query_embeddings, n_results, include, where=None):
        filas = [(id, x) for id, x in self.filas.items()
                 if not where or x['meta']['seleccion_predeterminada']]
        filas = filas[:n_results]
        return {'ids': [[id for id, _ in filas]],
                'metadatas': [[x['meta'] for _, x in filas]],
                'documents': [[x['doc'] for _, x in filas]],
                'distances': [[0.1] * len(filas)]}


class Cliente:
    def __init__(self):
        self.db = {}
    def list_collections(self):
        return list(self.db.values())
    def create_collection(self, *, name, metadata):
        c = Coleccion(metadata)
        c.name = name
        self.db[name] = c
        return c
    def get_collection(self, *, name):
        return self.db[name]


def _insumos(tmp_path):
    vista = {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'bt1', 'texto_embedding': 'Black Templars psyker',
         'texto_original_limpio': 'ABHOR THE WITCH: Against Psyker units precision applies',
         'metadata': {'documento': 'black_templars.pdf', 'pagina': 5, 'seleccion_predeterminada': True}},
        {'id': 'm1', 'texto_embedding': 'Munitorum marzo 2025 Battle Sisters',
         'texto_original_limpio': 'Battle Sisters Squad 10 models 105 pts',
         'metadata': {'documento': 'munitorum.pdf', 'pagina': 2, 'seleccion_predeterminada': False}},
    ]}
    banco = {'Esquema': 'wh40k.banco.recuperacion.v1', 'Casos': [
        {'id': 'bt', 'pregunta_es': '¿Qué pasa contra Psyker?',
         'consulta_en': 'What happens against a Psyker?',
         'respuesta_referencia': 'Precision', 'ambito_consulta': 'predeterminado',
         'evidencias': [{'documento': 'black_templars.pdf', 'pagina': 5,
                         'anclas': ['ABHOR THE WITCH', 'Against Psyker']}]},
        {'id': 'hist', 'pregunta_es': '¿Cuántos puntos Battle Sisters en 2025?',
         'consulta_en': 'How many 2025 points for Battle Sisters?',
         'respuesta_referencia': '105 pts', 'ambito_consulta': 'explicito',
         'evidencias': [{'documento': 'munitorum.pdf', 'pagina': 2,
                         'anclas': ['Battle Sisters Squad', '10 models 105 pts']}]},
    ]}
    cl = Cliente()
    modelo = Modelo()
    IndexarVista(vista, proyecto=tmp_path, embeddings=modelo, cliente=cl)
    col = cl.db['wh40k_rag_documentos_v1']
    return vista, banco, col, modelo


def test_rankings_separados_es_en_y_ambito(tmp_path):
    vista, banco, col, modelo = _insumos(tmp_path)
    rankings = CrearRankingsChroma(vista, banco, coleccion=col, embeddings=modelo)
    assert rankings['Resultados']['bt']['es'] == ['bt1']
    assert 'm1' in rankings['Resultados']['hist']['es']
    assert set(rankings['Resultados']) == {'bt', 'hist'}
    assert all('en' in x for x in rankings['Resultados'].values())


def test_reporte_es_realmente_evaluado(tmp_path):
    vista, banco, col, modelo = _insumos(tmp_path)
    reporte = GenerarReporte(vista, banco, coleccion=col, embeddings=modelo)
    assert reporte['Esquema'] == 'wh40k.evaluacion.chroma.v1'
    assert reporte['UsaGroq'] is False
    assert reporte['ResultadosRecuperacion']['RankingExterno'] is True
    assert reporte['ResultadosRecuperacion']['Resultados']['es']['Resumen']['Casos'] == 2
    assert reporte['ComparacionLexica']['es']['BM25'] is None


def test_reporte_con_baseline(tmp_path):
    vista, banco, col, modelo = _insumos(tmp_path)
    base = {'K': 5, 'TotalCasos': 2, 'Resultados': {
        l: {'Resumen': {'HitCualquierEvidencia@5': 0.5, 'HitTodasLasEvidencias@5': 0.5,
                        'MRR@5': 0.5}} for l in ('es', 'en')}}
    r = GenerarReporte(vista, banco, coleccion=col, embeddings=modelo, lexico=base)
    assert r['ComparacionLexica']['es']['BM25']['MRR@5'] == 0.5
    assert r['ComparacionLexica']['es']['Comparable'] is True


def test_indice_modificado_no_se_evalua(tmp_path):
    vista, banco, col, modelo = _insumos(tmp_path)
    col.metadata['huella_vista'] = 'cambiada'
    with pytest.raises(ValueError):
        CrearRankingsChroma(vista, banco, coleccion=col, embeddings=modelo)


def test_indice_incompleto_no_se_evalua(tmp_path):
    vista, banco, col, modelo = _insumos(tmp_path)
    del col.filas['bt1']
    with pytest.raises(ValueError):
        CrearRankingsChroma(vista, banco, coleccion=col, embeddings=modelo)


def test_comparacion_indica_no_comparable_si_k_distinto():
    r = {'TotalCasos': 1, 'Resultados': {l: {'Resumen': {'HitCualquierEvidencia@5': 1,
        'HitTodasLasEvidencias@5': 1, 'MRR@5': 1}} for l in ('es','en')}}
    old = copy.deepcopy(r)
    old['K'] = 10
    d = CompararConBM25(r, old, k=5)
    assert d['es']['Comparable'] is False


def test_guarda_reporte_en_proyecto(tmp_path):
    GuardarReporte({'ejemplo': True}, tmp_path/'Backend'/'preprocesos'/'eval.json', proyecto=tmp_path)
    assert json.loads((tmp_path/'Backend'/'preprocesos'/'eval.json').read_text())['ejemplo']


def test_no_guarda_fuera_del_proyecto(tmp_path):
    with pytest.raises(ValueError):
        GuardarReporte({}, tmp_path.parent/'no_permitido.json', proyecto=tmp_path)
