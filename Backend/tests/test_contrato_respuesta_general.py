"""Regresiones transversales: estructura, omisiones, títulos y compatibilidad.

Sin red, GPU, modelos adicionales ni llamadas reales a Groq.
"""
import json

from app.Generacion.AsistenteRAG import (
    FormatoRespuestaPorPasajes, VerificarRespuestaPorPasajes, ResponderPregunta,
)
from app.Generacion.ContratoRespuesta import AlertasContrato, ResumirContrato
from app.Generacion.ClienteGroq import ClienteGroq
from app.Recuperacion.RecuperacionMultiAspecto import RecuperacionMultiaspecto


FUENTES = [{
    'cita': 'F1', 'id': 'id-regla', 'documento': 'rules.pdf', 'pagina': 3,
    'seccion': 'MOVEMENT RULE', 'texto': 'MOVEMENT RULE: Each target must be visible.',
}]
PASAJES = {'F1-P1': {'cita': 'F1', 'texto': FUENTES[0]['texto'],
                    'documento': 'rules.pdf', 'pagina': 3}}


def test_formato_contrato_es_aditivo_y_conserva_esquema_historico():
    anterior = FormatoRespuestaPorPasajes(FUENTES, PASAJES)
    nuevo = FormatoRespuestaPorPasajes(FUENTES, PASAJES, contrato=True)
    props_anterior = anterior['json_schema']['schema']['properties']['afirmaciones']['items']['properties']
    props_nuevo = nuevo['json_schema']['schema']['properties']['afirmaciones']['items']['properties']
    assert set(props_anterior) == {'texto', 'fuente', 'pasaje'}
    assert set(props_nuevo) == {'texto', 'fuente', 'pasaje', 'funcion', 'sujeto'}
    assert nuevo['json_schema']['schema']['properties']['afirmaciones']['items']['required'] == list(props_nuevo)
    assert nuevo['json_schema']['name'] == anterior['json_schema']['name']


def test_validador_acepta_roles_y_rechaza_primer_rol_incorrecto():
    afirmacion = {'texto': 'Cada objetivo debe ser visible.', 'fuente': 'F1',
                  'pasaje': 'F1-P1', 'funcion': 'respuesta', 'sujeto': 'cada objetivo'}
    obj = {'estado': 'respondido', 'afirmaciones': [afirmacion]}
    estado, respuesta, citas, _ = VerificarRespuestaPorPasajes(json.dumps(obj), FUENTES, PASAJES)
    assert estado == 'respondido'
    assert 'F1' in respuesta and citas == ['F1']
    afirmacion['funcion'] = 'limite'
    estado, _, _, motivo = VerificarRespuestaPorPasajes(json.dumps(obj), FUENTES, PASAJES)
    assert estado == 'invalido' and motivo == 'ContratoRespuestaInvalido'
    # Datos viejos siguen aceptándose para simulaciones e informes históricos.
    obj['afirmaciones'] = [{k: v for k, v in afirmacion.items() if k in ('texto','fuente','pasaje')}]
    assert VerificarRespuestaPorPasajes(json.dumps(obj), FUENTES, PASAJES)[0] == 'respondido'


def test_alerta_si_falta_excepcion_literal_para_keywords_tecnicas():
    p = {'F1-P1': {'texto': 'EFFECT: your unit has a -1 penalty, excluding MONSTER and VEHICLE units.'}}
    a = [{'texto': 'Aplica una penalización de -1.', 'pasaje': 'F1-P1'}]
    alertas = AlertasContrato('¿Qué efecto tiene esta regla?', a, p)
    assert 'ExcepcionKeywordOmitida' in {x['tipo'] for x in alertas}
    a[0]['texto'] += ' No se aplica a MONSTER ni VEHICLE.'
    assert not any(x['tipo'] == 'ExcepcionKeywordOmitida' for x in AlertasContrato('¿Qué efecto tiene esta regla?', a, p))


def test_contrato_para_frontend_no_supone_veracidad():
    a = [{'texto':'El líder obtiene un beneficio.', 'funcion':'respuesta', 'sujeto':'líder'},
         {'texto':'Solo hasta el siguiente turno.', 'funcion':'limite', 'sujeto':'líder'}]
    result = ResumirContrato(a)
    assert result['sujeto']=='líder'
    assert result['limites'] == ['Solo hasta el siguiente turno.']
    assert result['certificacion_semantica'] is False


class BuscadorConTitulos:
    def __init__(self):
        self.chunks = {
            'encontrado': {'texto_original_limpio': 'General rule about walking.',
                           'metadata': {'seleccion_predeterminada': True,
                                        'seccion_candidata': 'MOVEMENT'}},
            'rescatado': {'texto_original_limpio': 'FAITHFUL SQUIRES rule in source.',
                          'metadata': {'seleccion_predeterminada': True,
                                       'seccion_candidata': 'FAITHFUL SQUIRES'}},
            'bloqueado': {'texto_original_limpio': 'FAITHFUL SQUIRES old restricted table',
                          'metadata': {'seleccion_predeterminada': False,
                                       'seccion_candidata': 'FAITHFUL SQUIRES'}},
        }

    def buscar(self, consulta, *, ambito, k):
        c = self.chunks['encontrado']
        return [{'id':'encontrado', 'texto':c['texto_original_limpio'], 'metadata':c['metadata']}]


def test_rescate_encabezado_sin_sacrificar_scope_y_sin_modelos():
    base = BuscadorConTitulos()
    resultados = RecuperacionMultiaspecto(base).buscar('¿Qué efecto tiene Faithful Squires?', k=2)
    assert resultados[0]['id'] == 'rescatado'
    assert 'bloqueado' not in {r['id'] for r in resultados}
    assert len(resultados) == 2


def test_generacion_real_simulada_utiliza_nuevo_contrato_sin_dos_llamadas():
    llamadas=[]
    def transporte(payload):
        llamadas.append(payload)
        pr=payload['response_format']['json_schema']['schema']['properties']['afirmaciones']['items']['properties']
        assert 'funcion' in pr and 'sujeto' in pr
        pid=pr['pasaje']['enum'][0]
        obj={'estado':'respondido','afirmaciones':[{
            'texto':'La unidad puede moverse cuando se cumplen los requisitos.',
            'fuente':'F1','pasaje':pid,'funcion':'respuesta','sujeto':'la unidad'}]}
        return {'model':'openai/gpt-oss-20b',
                'choices':[{'message':{'content':json.dumps(obj)},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':350,'completion_tokens':75,'total_tokens':425}}
    cliente=ClienteGroq(api_key='falsa',transporte=transporte)
    class Buscador:
        def buscar(self,pregunta,*,ambito,k):
            return [{'id':'a','texto':'MOVEMENT RULE: A unit may move if eligible.',
                     'metadata':{'documento':'rules.pdf','pagina':3,
                                 'ambito':'reglas_generales','seleccion_predeterminada':True,
                                 'seccion_candidata':'MOVEMENT RULE'}}]
    r=ResponderPregunta('¿Qué permite esta regla?', buscador=Buscador(),
                       cliente=cliente, auditoria_semantica='no',
                       limite_tokens_consulta=4600)
    assert r['Estado'] == 'RespuestaConCitas'
    assert len(llamadas)==1
    assert r['ContratoRespuesta']['formato']=='roles_v2'
    assert r['ContratoRespuesta']['certificacion_semantica'] is False
