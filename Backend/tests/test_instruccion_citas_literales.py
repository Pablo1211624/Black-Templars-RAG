"""Pruebas offline: citar secuencias continuas sin relajar la validación."""
import json

from app.Generacion.AsistenteRAG import CrearMensajes, VerificarRespuestaEstructurada


def fuente_battleshock():
    return {
        'cita': 'F1',
        'id': 'wh40k_v_aed13bb8a97718a0e4c5da44',
        'documento': 'core_rules.pdf',
        'pagina': 9,
        'texto': (
            'While a unit is battle-shocked:\n'
            'The Objective Control (OC) characteristic of all of its models is \n'
            'modified to ‘-’ (02.02).\n'
            'Its controlling player cannot target that unit with stratagems.'
        ),
        'seccion': 'BATTLE-SHOCK ROLLS',
        'ambito': 'reglas_generales',
        'version_candidata': '',
        'riesgos': [],
        'vigencia_verificada': False,
    }


def respuesta_con_extracto(extracto):
    return json.dumps({
        'estado': 'respondido',
        'afirmaciones': [{
            'texto': 'La característica de control de objetivo pasa a guion.',
            'fuente': 'F1',
            'evidencia_literal': extracto,
        }],
    }, ensure_ascii=False)


def test_el_prompt_prohibe_citas_abreviadas_y_distingue_idiomas():
    mensajes = CrearMensajes('¿Qué es battle-shock?', [fuente_battleshock()], estructurado=True)
    instrucciones = mensajes[0]['content']
    assert 'NUNCA abrevies una cita usando puntos suspensivos' in instrucciones
    assert 'SECUENCIA CONTINUA' in instrucciones
    assert 'IDIOMA ORIGINAL' in instrucciones
    assert 'CADA evidencia_literal' in instrucciones


def test_se_acepta_un_extracto_continuo_aunque_haya_salto_de_linea():
    estado, respuesta, citas, _ = VerificarRespuestaEstructurada(
        respuesta_con_extracto('models is modified to ‘-’'), [fuente_battleshock()])
    assert estado == 'respondido'
    assert ' [F1]' in respuesta
    assert citas == ['F1']


def test_se_rechaza_una_cita_con_palabras_omitidas():
    estado, respuesta, citas, motivo = VerificarRespuestaEstructurada(
        respuesta_con_extracto('OC characteristic ... is modified to ‘-’'), [fuente_battleshock()])
    assert estado == 'invalido'
    assert motivo == 'ExtractoNoCoincideConFuente'
    assert respuesta == ''
    assert citas == []
