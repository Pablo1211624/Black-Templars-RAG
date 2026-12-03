"""Pruebas del nuevo reranker, sin descargar modelos ni consultar Groq."""
from copy import deepcopy
from types import SimpleNamespace
import pytest

from app.Recuperacion.RerankerLocal import ReordenarCandidatos
from app.Recuperacion.IndiceChromaLocal import HuellaVista
from app.Recuperacion.RecuperadorHibrido import RecuperadorHibrido


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.pares = []

    def predict(self, pares):
        self.pares = pares
        return self.scores


def test_reordena_y_no_modifica_originales():
    orig = [{'id': 'a', 'texto': 'campaña'}, {'id': 'b', 'texto': 'límite general'}]
    copia = deepcopy(orig)
    fake = FakeReranker([0.1, 0.9])
    resultado = ReordenarCandidatos('¿cuántos?', orig, reranker=fake)
    assert [x['id'] for x in resultado] == ['b', 'a']
    assert resultado[0]['puntaje_rerank'] == 0.9
    assert fake.pares == [('¿cuántos?', 'campaña'), ('¿cuántos?', 'límite general')]
    assert orig == copia


def test_empates_conservan_orden_rrf():
    entrada = [{'id': 'a', 'texto': 'a'}, {'id': 'b', 'texto': 'b'}]
    assert [x['id'] for x in ReordenarCandidatos('q', entrada, reranker=FakeReranker([2, 2]))] == ['a', 'b']


@pytest.mark.parametrize('scores', [[1], [1, float('nan')], [1, float('inf')], ['no', 2]])
def test_rechaza_puntuaciones_invalidas(scores):
    with pytest.raises(ValueError):
        ReordenarCandidatos('q', [{'id': 'a', 'texto': 'A'}, {'id': 'b', 'texto': 'B'}],
                            reranker=FakeReranker(scores))


def test_hibrido_rerank_rescata_candidato_fuera_de_top2(monkeypatch):
    vista = {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': x, 'texto_embedding': x, 'texto_original_limpio': x,
         'metadata': {'documento': 'rules.pdf', 'pagina': i + 1, 'seleccion_predeterminada': True}}
        for i, x in enumerate(('a', 'b', 'c'))]}

    class Coleccion:
        metadata = {'modelo': 'modelo', 'huella_vista': HuellaVista(vista), 'estado': 'listo'}
        def count(self):
            return 3

    import app.Recuperacion.RecuperadorHibrido as mod
    monkeypatch.setattr(mod, 'BuscarEvidencias', lambda *args, **kwargs:
                        [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}])
    monkeypatch.setattr(mod.BuscadorLexico, 'buscar', lambda *args, **kwargs: ['a', 'b', 'c'])
    fake = FakeReranker([0.1, 0.2, 0.9])
    recuperador = RecuperadorHibrido(vista, coleccion=Coleccion(),
                                      embeddings=SimpleNamespace(nombre='modelo'),
                                      candidatos=5, reranker=fake, rerank_top=3)
    resultado = recuperador.buscar('consulta', k=2)
    assert [x['id'] for x in resultado] == ['c', 'b']
    assert [x[1] for x in fake.pares] == ['a', 'b', 'c']
