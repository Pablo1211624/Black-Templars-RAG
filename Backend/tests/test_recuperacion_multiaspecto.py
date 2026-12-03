"""Colocar en Backend/tests/test_recuperacion_multiaspecto.py"""
import json
from pathlib import Path

from app.Recuperacion.RecuperacionMultiAspecto import (
    SepararAspectos, ConsultaLexicaAspecto, RecuperacionMultiaspecto,
)
from app.Procesamiento.EvaluadorRecuperacionRAG import BuscadorLexico, ResolverBanco


def test_no_dividir_nombres_de_unidades():
    assert len(SepararAspectos('¿Puedo llevar Chaplains y Crusader Squads?')) == 1


def test_dividir_dos_preguntas_explicitas():
    partes = SepararAspectos('¿Cuándo uso la estratagema y qué significa TARGET?')
    assert len(partes) == 2
    assert partes[1].startswith('qué significa')


def test_refuerzo_encabezados_no_inventa_respuestas():
    s = ConsultaLexicaAspecto('¿Qué indican WHEN y TARGET en las reglas generales?')
    assert 'USING STRATAGEMS' in s
    assert 'Which units it can target' not in s


def test_banco45_valida_en_corpus_real():
    backend = Path(__file__).resolve().parents[1]
    vista = json.loads((backend/'preprocesos'/'VistaRecuperacionRAG.json').read_text(encoding='utf-8'))
    banco = json.loads((backend/'preprocesos'/'Banco45NuevasRAG.json').read_text(encoding='utf-8'))
    casos=ResolverBanco(vista,banco)
    assert len(casos)==45
    assert sum(len(c['_evidencias_resueltas']) for c in casos)==47


def test_pregunta_multifuente_reserva_las_dos_evidencias():
    backend=Path(__file__).resolve().parents[1]
    vista=json.loads((backend/'preprocesos'/'VistaRecuperacionRAG.json').read_text(encoding='utf-8'))
    lex=BuscadorLexico(vista)
    clase=type('BuscadorSimulado', (), {})
    sim=clase()
    sim.lexico=lex
    sim.chunks=lex.chunks
    # Imitamos una búsqueda combinada que, sin diversidad, omite la definición
    # del reglamento; no se llama a Groq ni a ChromaDB.
    ids_lex=lex.buscar('Slayers of Abominations',ambito='predeterminado',k=5)
    def buscar_original(consulta, *, ambito, k):
        return [{'id':i,'texto':sim.chunks[i]['texto_original_limpio'],
                 'metadata':sim.chunks[i]['metadata']} for i in ids_lex[:k]]
    sim.buscar=buscar_original
    nuevo=RecuperacionMultiaspecto(sim)
    r=nuevo.buscar('¿Cuándo se utiliza Slayers of Abominations y qué indican WHEN y TARGET en las reglas generales?',
                   ambito='predeterminado',k=5)
    ids={c['id'] for c in r}
    assert 'wh40k_v_715487ac61764334e0a528b6' in ids
    assert 'wh40k_v_9528bb81b58e7eb352a60c0a' in ids
    assert len(r)<=5
