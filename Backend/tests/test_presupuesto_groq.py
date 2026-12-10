"""Regresiones sin API: presupuesto por pregunta y cuota diaria local."""
from __future__ import annotations
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from app.Generacion.ClienteGroq import ClienteGroq
from app.Generacion.PresupuestoGroq import (
    ClienteGroqPresupuestado, EstimarTokensPeticion, PresupuestoInsuficiente)
from app.Generacion.AsistenteRAG import (
    EscogerPasajesEconomicos, ConstruirPasajesPorRegla, ResponderPregunta)
from evaluacion.EvaluarCalidadRAG import tokens_ultimas_24h


def _cliente_fake(uso=100, *, auditoria='respaldada'):
    llamadas = []
    def responder(payload):
        llamadas.append(payload)
        nombre = payload.get('response_format', {}).get('json_schema', {}).get('name')
        if nombre == 'respuesta_rag_por_pasajes':
            pasaje = payload['response_format']['json_schema']['schema']['properties'][
                'afirmaciones']['items']['properties']['pasaje']['enum'][0]
            cita = pasaje.split('-')[0]
            obj = {'estado':'respondido', 'afirmaciones':[{
                'texto':'La unidad está autorizada bajo las condiciones de la fuente.',
                'fuente': cita, 'pasaje':pasaje}]}
        elif nombre == 'auditoria_semantica_rag':
            obj = {'revisiones':[{'indice':1,'veredicto':auditoria,
                                  'motivo':'Revisadas las condiciones'}],
                   'cobertura':'completa', 'faltantes':''}
        else:
            raise AssertionError('No se esperaba otra llamada: '+str(nombre))
        return {'choices':[{'message':{'content':json.dumps(obj)},
                             'finish_reason':'stop'}],
                'model':'openai/gpt-oss-20b',
                'usage':{'prompt_tokens':uso-20,'completion_tokens':20,
                         'total_tokens':uso}}
    c=ClienteGroq(modelo='openai/gpt-oss-20b',api_key='fake',transporte=responder)
    return c,llamadas


class _Buscador:
    def __init__(self, texto):
        self.texto=texto
    def buscar(self, pregunta, *, k, ambito):
        return [{'id':'ejemplo', 'texto': self.texto,
                 'metadata':{'documento':'core_rules.pdf','pagina':16,
                             'seccion_candidata':'FIGHT',
                             'seleccion_predeterminada':True}}]


def test_presupuesto_cuenta_real_y_bloquea_llamada_antes_de_enviar():
    llamadas=[]
    def transporte(payload):
        llamadas.append(payload)
        return {'choices':[{'message':{'content':'Respuesta de prueba'}, 'finish_reason':'stop'}],
                'usage':{'total_tokens':1700}}
    cli=ClienteGroq(api_key='fake',transporte=transporte)
    c=ClienteGroqPresupuestado(cli, limite=2600)
    m=[{'role':'system','content':'Sistemas y fuentes.'},
       {'role':'user','content':'Pregunta y evidencia.'}]
    c.generar(m, max_tokens=300)
    assert c.consumidos == 1700
    with pytest.raises(PresupuestoInsuficiente):
        c.generar(m, max_tokens=850)
    assert len(llamadas)==1
    assert c.informe()['llamadas_realizadas']==1


def test_estima_esquema_json_y_salida_maxima():
    m=[{'role':'system','content':'Evidencia.'},
       {'role':'user','content':'Dato.'}]
    e=EstimarTokensPeticion(m,300)
    assert EstimarTokensPeticion(m,800)>e
    assert EstimarTokensPeticion(m,300,{'schema':'X'*1500})>e


def test_pasajes_economicos_no_recortan_extractos():
    fuentes=[{'cita':'F1','texto':'WHEN: Fight phase. TARGET: This model. EFFECT: +2 A.',
              'documento':'a.pdf','pagina':2},
             {'cita':'F2','texto':'[PRECISION] A character can be selected.',
              'documento':'b.pdf','pagina':4}]
    originales=ConstruirPasajesPorRegla(fuentes)
    seleccion=EscogerPasajesEconomicos('¿Cuándo y qué hace [PRECISION]?', fuentes, originales,
                                       max_caracteres=800)
    assert any(p['cita']=='F1' for p in seleccion.values())
    assert any(p['cita']=='F2' for p in seleccion.values())
    assert all(p['texto'] in fuentes[int(p['cita'][1:])-1]['texto'] for p in seleccion.values())


def test_rag_presupuesto_incluye_auditoria_y_permanece_bajo_limite():
    cli,llamadas=_cliente_fake(uso=200)
    r=ResponderPregunta('¿Puede esta unidad combatir bajo las condiciones de la regla?',
                        buscador=_Buscador('FIGHT: A unit can fight if it is eligible.'),
                        cliente=cli, auditoria_semantica='auto',
                        limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaConCitas'
    assert len(llamadas)==2
    assert r['PresupuestoTokens']['llamadas_realizadas']==2
    assert sum(r['PresupuestoTokens']['uso_reportado_o_reservado'])==400
    assert all(p['max_completion_tokens'] <= 850 for p in llamadas)


def test_si_auditar_excede_cuota_no_se_llama_y_no_se_aprueba_como_verificada():
    cli,llamadas=_cliente_fake(uso=3900)
    r=ResponderPregunta('¿Puede esta unidad combatir bajo las condiciones de la regla?',
                        buscador=_Buscador('FIGHT: A unit can fight if it is eligible.'),
                        cliente=cli, auditoria_semantica='auto',
                        limite_tokens_consulta=4600)
    assert len(llamadas)==1
    assert r['AuditoriaSemantica']['estado']=='omitida_por_presupuesto'
    assert r['Estado']=='RespuestaRequiereRevision'
    assert r['RespuestaCandidata']


def test_cuota_24_horas_conserva_resultados_historicos_sin_crear_dependencias(tmp_path):
    now=datetime.now(timezone.utc)
    archivo=tmp_path/'evaluacion_demo_v1_k5.csv'
    with archivo.open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['fecha_utc','tokens_totales'])
        wr.writeheader()
        wr.writerow({'fecha_utc':now.isoformat(),'tokens_totales':'4100'})
        wr.writerow({'fecha_utc':(now-timedelta(hours=25)).isoformat(),
                     'tokens_totales':'8500'})
    assert tokens_ultimas_24h(tmp_path,ahora=now)==4100
    assert tokens_ultimas_24h(tmp_path/'inexistente',ahora=now)==0


def test_contexto_extenso_se_compacta_antes_de_llamar_groq():
    cli,llamadas=_cliente_fake(uso=220)
    class CincoFuentes:
        def buscar(self, pregunta, *, k, ambito):
            return [{'id':f'c{i}', 'texto':
                     ('RULE: This model may fight if it is eligible. '
                      'RESTRICTIONS: Cannot do so if it is not eligible. ')*22,
                     'metadata':{'documento':f'core_{i}.pdf','pagina':2,
                                 'seccion_candidata':'Eligibility',
                                 'seleccion_predeterminada':True}}
                    for i in range(1,6)][:k]
    r=ResponderPregunta('¿Puede combatir una unidad elegible?', buscador=CincoFuentes(),
                        cliente=cli, k=5, auditoria_semantica='no',
                        limite_tokens_consulta=4600)
    assert r['Estado']=='RespuestaConCitas'
    assert len(llamadas)==1
    p=llamadas[0]
    assert EstimarTokensPeticion(p['messages'], p['max_completion_tokens'],
                                p['response_format']) <= 4600
    assert r['PresupuestoTokens']['tokens_registrados']==220
