"""Diagnóstico seguro de citas fallidas, completamente offline."""
import json

from app.Generacion.AsistenteRAG import (
    DiagnosticarExtractosNoCoincidentes, ResponderPregunta,
)
from app.Generacion.ClienteGroq import ClienteGroq, MODELO_GROQ_DEFECTO


class BuscadorFijo:
    def buscar(self, pregunta, *, ambito, k):
        return [{
            'id': 'ejemplo-battleshock',
            'texto': 'If a unit is Battle-shocked, that unit has an OC characteristic of 0.',
            'metadata': {
                'documento': 'core_rules.pdf', 'pagina': 9,
                'seleccion_predeterminada': True,
                'riesgos_preindexacion': [],
                'requiere_revision': False,
            },
        }]


def cliente_fijo(extracto):
    contenido = json.dumps({
        'estado': 'respondido',
        'afirmaciones': [{
            'texto': 'La unidad tiene OC cero.',
            'fuente': 'F1',
            'evidencia_literal': extracto,
        }],
    })
    def transporte(_):
        return {'model': MODELO_GROQ_DEFECTO,
                'choices': [{'message': {'content': contenido}, 'finish_reason': 'stop'}],
                'usage': {'total_tokens': 23}}
    return ClienteGroq(api_key='token-ficticio', transporte=transporte)


def test_extracto_incorrecto_se_bloquea_y_se_conserva_diagnostico():
    r = ResponderPregunta('¿Qué hace battle shock?', buscador=BuscadorFijo(),
                         cliente=cliente_fijo('An OC characteristic of 1.'))
    assert r['Estado'] == 'RespuestaSinRespaldo'
    assert r['Motivo'] == 'ExtractoNoCoincideConFuente'
    assert r['CitasUsadas'] == []
    assert 'La unidad tiene OC cero.' not in r['Respuesta']
    assert r['DiagnosticoExtractos'] == [{
        'afirmacion': 1,
        'fuente': 'F1',
        'id_fragmento': 'ejemplo-battleshock',
        'documento': 'core_rules.pdf',
        'pagina': 9,
        'extracto_rechazado': 'An OC characteristic of 1.',
        'observacion': 'No coincide literalmente con el fragmento de esta fuente.',
    }]


def test_extracto_valido_no_produce_diagnostico():
    r = ResponderPregunta('¿Qué hace battle shock?', buscador=BuscadorFijo(),
                         cliente=cliente_fijo('OC characteristic of 0.'))
    assert r['Estado'] == 'RespuestaConCitas'
    assert 'DiagnosticoExtractos' not in r


def test_diagnostico_no_acepta_citas_de_fuentes_ajenas():
    respuesta = json.dumps({'estado': 'respondido', 'afirmaciones': [
        {'fuente': 'F2', 'texto': 'Incorrecto', 'evidencia_literal': 'OC characteristic of 1.'}
    ]})
    assert DiagnosticarExtractosNoCoincidentes(respuesta, []) == []
