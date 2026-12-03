"""Pruebas del puente léxico ES→EN sin descarga de modelos ni Groq."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.Procesamiento.EvaluadorRecuperacionRAG import BuscadorLexico
from app.Recuperacion.ConsultasMultilingue import AmpliarConsultaLexica
from app.Recuperacion.IndiceChromaLocal import HuellaVista
from app.Recuperacion.RecuperadorHibrido import RecuperadorHibrido


def _vista():
    return {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'regla', 'texto_embedding': 'You cannot include more than one hero model in your army.',
         'texto_original_limpio': 'You cannot include more than one hero model in your army.',
         'metadata': {'documento': 'rules.pdf', 'pagina': 10, 'seleccion_predeterminada': True}},
        {'id': 'irrelevante', 'texto_embedding': 'A battle lasts multiple turns.',
         'texto_original_limpio': 'A battle lasts multiple turns.',
         'metadata': {'documento': 'rules.pdf', 'pagina': 1, 'seleccion_predeterminada': True}},
        {'id': 'historico', 'texto_embedding': 'You can include more than two hero models in your army.',
         'texto_original_limpio': 'You can include more than two hero models in your army.',
         'metadata': {'documento': 'old.pdf', 'pagina': 3, 'seleccion_predeterminada': False}},
    ]}


def test_ingles_permanece_intacto():
    consulta = 'How many hero models can I include in my army?'
    assert AmpliarConsultaLexica(consulta) == consulta


def test_espanol_traduce_conceptos_sin_especializar_unidades():
    resultado = AmpliarConsultaLexica('¿Cuántos héroes puedo tener en mi ejército?')
    for termino in ('how', 'many', 'hero', 'army', 'include'):
        assert termino in resultado.lower()


def test_las_consultas_espanolas_activan_bm25_sobre_texto_ingles():
    lexico = BuscadorLexico(_vista())
    pregunta = '¿Cuántos héroes puedo tener en mi ejército?'
    assert not lexico.buscar(pregunta, k=5)
    assert lexico.buscar(AmpliarConsultaLexica(pregunta), k=5)[0] == 'regla'
    assert 'historico' not in lexico.buscar(AmpliarConsultaLexica(pregunta), k=5)


def test_recuperador_incorpora_candidato_lexico_en_espanol(monkeypatch):
    import app.Recuperacion.RecuperadorHibrido as mod

    vista = _vista()
    coleccion = SimpleNamespace(metadata={
        'modelo': 'prueba', 'huella_vista': HuellaVista(vista), 'estado': 'listo'},
        count=lambda: len(vista['Chunks']))
    emb = SimpleNamespace(nombre='prueba')
    monkeypatch.setattr(mod, 'BuscarEvidencias', lambda *args, **kwargs: [{'id': 'irrelevante'}])
    recuperador = RecuperadorHibrido(vista, coleccion=coleccion, embeddings=emb, candidatos=5)
    ids = [h['id'] for h in recuperador.buscar('¿Cuántos héroes puedo tener en mi ejército?', k=2)]
    assert 'regla' in ids
    assert 'historico' not in ids


def test_no_agrega_terminos_a_ingles_con_nombre_propio():
    consulta = "Can I include Sword Brethren in my army?"
    assert AmpliarConsultaLexica(consulta) == consulta


@pytest.mark.parametrize('entrada', ['', '   ', 3, None])
def test_consultas_invalidas(entrada):
    with pytest.raises(ValueError):
        AmpliarConsultaLexica(entrada)
