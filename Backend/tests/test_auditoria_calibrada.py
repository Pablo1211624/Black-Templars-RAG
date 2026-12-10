"""Cobertura multi-aspecto, diagnóstico de auditoría y presupuesto: sin red."""
from __future__ import annotations
import json
import pytest

from app.Generacion.AsistenteRAG import ResponderPregunta, AlertasCoberturaPregunta
from app.Generacion.ClienteGroq import ClienteGroq
from app.Generacion.PresupuestoGroq import (
    ClienteGroqPresupuestado, EstimarTokensPeticion, PresupuestoInsuficiente)
from app.Generacion.VerificadorSemantico import AuditarConGroq


PREGUNTA = ('¿Qué recupera Steel Font durante tu fase de mando '
            'y qué requisito tiene el portador?')
REGLA = ('STEEL FONT. Adeptus Astartes Terminator model only. '
         'While the bearer is leading a unit, in your Command phase, '
         'you can return 1 destroyed Bodyguard model to that unit.')


class BuscadorFijo:
    def buscar(self, pregunta, *, k, ambito):
        return [{'id': 'regla-steel-font', 'texto': REGLA,
                 'metadata': {'documento': 'space-marines.pdf', 'pagina': 13,
                              'seccion_candidata': 'STEEL FONT',
                              'seleccion_predeterminada': True}}]


def simulacion(*, auditoria='completa', finalizacion='stop', respuesta_invalida=False):
    llamados=[]
    def transporte(payload):
        tipo=payload['response_format']['json_schema']['name']
        llamados.append((tipo, payload))
        if tipo == 'respuesta_rag_por_pasajes':
            schema=payload['response_format']['json_schema']['schema']['properties'][
                'afirmaciones']['items']['properties']
            pid=schema['pasaje']['enum'][0]
            roles='funcion' in schema
            def claim(texto, funcion, sujeto):
                obj={'texto':texto,'fuente':'F1','pasaje':pid}
                if roles:
                    obj.update({'funcion':funcion,'sujeto':sujeto})
                return obj
            contenido={'estado':'respondido','afirmaciones':[
                claim('Durante la fase de mando devuelve un modelo Bodyguard destruido '
                      'si el portador lidera la unidad.', 'respuesta','Steel Font'),
                claim('El portador debe ser un modelo Adeptus Astartes Terminator.',
                      'condicion','el portador')]}
        elif tipo == 'auditoria_semantica_rag':
            contenido={'revisiones':[
                {'indice':1,'veredicto':'respaldada','motivo':'Efecto y fase coinciden.'},
                {'indice':2,'veredicto':'respaldada','motivo':'Requisito del portador.'}],
                'cobertura':auditoria,'faltantes':'' if auditoria=='completa' else 'Falta condición.'}
        else:
            raise AssertionError(tipo)
        return {'model':'openai/gpt-oss-20b',
                'choices':[{'message':{'content':'{invalid' if respuesta_invalida and tipo=='auditoria_semantica_rag' else json.dumps(contenido)},
                            'finish_reason':finalizacion if tipo=='auditoria_semantica_rag' else 'stop'}],
                'usage':{'prompt_tokens':350,'completion_tokens':120,'total_tokens':470}}
    return ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada',
                       transporte=transporte), llamados


def test_st_font_una_fuente_responde_dos_aspectos_sin_bloqueo_lexico():
    cliente, llamadas=simulacion()
    respuesta=ResponderPregunta(PREGUNTA, buscador=BuscadorFijo(), cliente=cliente,
                                auditoria_semantica='auto', limite_tokens_consulta=4600)
    assert respuesta['Estado']=='RespuestaConCitas'
    assert respuesta['CitasUsadas']==['F1']
    assert not any(a['tipo']=='CoberturaMultiaspectoPorRevisar'
                   for a in respuesta['AlertasSoporte'])
    assert len(llamadas)==1  # ausencia de falsa señal evita auditoría innecesaria
    assert respuesta['RevisionSemanticaPendiente'] is True


def test_st_font_auditoria_completa_por_un_unico_pasaje_reutilizado():
    cliente, llamadas=simulacion()
    r=ResponderPregunta(PREGUNTA, buscador=BuscadorFijo(), cliente=cliente,
                        auditoria_semantica='siempre', limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaConCitas'
    assert r['AuditoriaSemantica']['estado']=='revisada'
    assert len(llamadas)==2
    consulta=json.loads(llamadas[1][1]['messages'][1]['content'])
    assert len(consulta['pasajes'])==1  # no se duplica el pasaje por afirmación
    assert len(consulta['afirmaciones'])==2
    assert len(consulta['aspectos'])==2
    assert 'Terminator' in next(iter(consulta['pasajes'].values()))


def test_auditoria_detecta_aspecto_faltante_con_una_cita():
    cliente,_=simulacion(auditoria='incompleta')
    r=ResponderPregunta(PREGUNTA, buscador=BuscadorFijo(), cliente=cliente,
                       auditoria_semantica='siempre', limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaRequiereRevision'
    assert r['AuditoriaSemantica']['cobertura']=='incompleta'


@pytest.mark.parametrize('finalizacion,invalida,codigo',[
    ('length',False,'FinalizacionIncompleta'),
    ('stop',True,'JSONInvalido'),
])
def test_auditoria_invalida_diagnostico_especifico(finalizacion,invalida,codigo):
    cliente,_=simulacion(finalizacion=finalizacion,respuesta_invalida=invalida)
    r=ResponderPregunta(PREGUNTA, buscador=BuscadorFijo(), cliente=cliente,
                       auditoria_semantica='siempre', limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaRequiereRevision'
    assert r['AuditoriaSemantica']['motivo_no_valida']==codigo
    assert r['Motivo']=='AuditoriaNoValida'
    assert 'respuesta_rag_por_pasajes' not in json.dumps(r['AuditoriaSemantica'])


def test_estimacion_se_calibra_solo_con_uso_observado_y_respeta_limite():
    enviados=[]
    def transporte(payload):
        enviados.append(payload)
        return {'model':'openai/gpt-oss-20b',
                'choices':[{'message':{'content':'Prueba.'},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':180,'completion_tokens':60,'total_tokens':240}}
    c=ClienteGroqPresupuestado(ClienteGroq(api_key='simulada',transporte=transporte),
                              limite=1500)
    mensajes=[{'role':'system','content':'Sistema y reglas '+('a'*300)},
              {'role':'user','content':'Reglas y evidencia '+('b'*300)}]
    antes=EstimarTokensPeticion(mensajes,300)
    c.generar(mensajes,max_tokens=300)
    despues=EstimarTokensPeticion(mensajes,300,
                                  bytes_por_token=c._bytes_por_token)
    assert 2.0 <= c._bytes_por_token <= 2.6
    assert despues <= antes
    assert c.consumidos==240
    assert c.informe()['calibraciones']
    # El límite continúa aplicado con la estimación y el consumo REAL.
    with pytest.raises(PresupuestoInsuficiente):
        c.generar(mensajes,max_tokens=850)
    assert len(enviados)==1

@pytest.mark.parametrize('contenido,codigo', [
    ({'revisiones': [], 'cobertura': 'completa', 'faltantes': ''},
     'CoberturaOCantidadInvalida'),
    ({'revisiones': [{'indice': 1, 'veredicto': [], 'motivo': 'x'},
                    {'indice': 2, 'veredicto': 'respaldada', 'motivo': 'y'}],
      'cobertura': 'completa', 'faltantes': ''}, 'RevisionInvalida'),
    ({'revisiones': [{'indice': 1, 'veredicto': 'respaldada', 'motivo': 'x'},
                    {'indice': 2, 'veredicto': 'respaldada', 'motivo': 'y'}],
      'cobertura': [], 'faltantes': ''}, 'CoberturaOCantidadInvalida'),
])
def test_auditoria_json_con_tipos_erroneos_no_rompe_orquestador(contenido,codigo):
    def transporte(payload):
        tipo=payload['response_format']['json_schema']['name']
        if tipo=='respuesta_rag_por_pasajes':
            pid=payload['response_format']['json_schema']['schema']['properties'][
                'afirmaciones']['items']['properties']['pasaje']['enum'][0]
            return {'model':'openai/gpt-oss-20b','choices':[
                {'message':{'content':json.dumps({'estado':'respondido','afirmaciones':[
                    {'texto':'Devuelve un Bodyguard durante la fase de mando.', 'fuente':'F1','pasaje':pid,
                     'funcion':'respuesta','sujeto':'portador'},
                    {'texto':'Solo un Terminator puede portarlo.', 'fuente':'F1','pasaje':pid,
                     'funcion':'condicion','sujeto':'portador'}]})}, 'finish_reason':'stop'}],
                    'usage':{'total_tokens':200}}
        return {'model':'openai/gpt-oss-20b',
                'choices':[{'message':{'content':json.dumps(contenido)},'finish_reason':'stop'}],
                'usage':{'total_tokens':100}}
    cliente=ClienteGroq(api_key='simulada',transporte=transporte)
    r=ResponderPregunta(PREGUNTA,buscador=BuscadorFijo(),cliente=cliente,
                       auditoria_semantica='siempre', limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaRequiereRevision'
    assert r['AuditoriaSemantica']['motivo_no_valida']==codigo
