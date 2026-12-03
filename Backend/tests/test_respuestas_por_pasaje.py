"""Verifica que el RAG pueda redactar respuestas propias con evidencia por ID.

No usa internet, Groq real, embeddings ni nuevos modelos.
"""
import json
from collections import Counter

from app.Generacion.AsistenteRAG import (
    AlertasSoportePorPasajes,
    ConstruirPasajes,
    CrearMensajesPorPasajes,
    FormatoRespuestaPorPasajes,
    ResponderPregunta,
    VerificarRespuestaPorPasajes,
)
from app.Generacion.ClienteGroq import ClienteGroq
from evaluacion.EvaluarCalidadRAG import extraer_fila


def fuente(cita, texto):
    return {'cita': cita, 'texto': texto, 'id':'id-'+cita,
            'documento':'ejemplo.pdf', 'pagina':2,'seccion':'REGLA 1',
            'ambito':'reglas_generales','version_candidata':'',
            'vigencia_verificada':False,'riesgos': []}


def _base():
    return [fuente('F1',
        'The unit has Fights First. If every model has Fights First, the unit fights first. '
        'This rule applies only during the Fight phase.')]


def test_pasajes_provienen_del_documento_y_tienen_ids_protegidos():
    f=_base()
    pasajes=ConstruirPasajes(f,ventana=30,solape=5)
    assert 'F1-P1' in pasajes
    assert len(pasajes)>=1
    for v in pasajes.values():
        assert v['texto'] in f[0]['texto']


def test_parafrasis_es_valida_sin_copiar_texto_original():
    f=_base(); p=ConstruirPasajes(f)
    respuesta={'estado':'respondido','afirmaciones':[
        {'texto':'La unidad actúa primero durante la fase de combate.',
         'fuente':'F1','pasaje':'F1-P1'}]}
    estado,texto,citas,motivo=VerificarRespuestaPorPasajes(json.dumps(respuesta),f,p)
    assert estado=='respondido'
    assert 'actúa primero' in texto
    assert citas==['F1']
    assert motivo=='PasajesVerificados'


def test_no_se_puede_citar_un_pasaje_que_no_existe_o_de_otra_fuente():
    f=_base()+[fuente('F2','The target unit has 1 OC.')]
    p=ConstruirPasajes(f)
    obj={'estado':'respondido','afirmaciones':[
        {'texto':'Tiene un OC.', 'fuente':'F1','pasaje':'F2-P1'}]}
    assert VerificarRespuestaPorPasajes(json.dumps(obj),f,p)[3]=='PasajeDesconocidoODeOtraFuente'
    obj['afirmaciones'][0]['pasaje']='F1-P888'
    assert VerificarRespuestaPorPasajes(json.dumps(obj),f,p)[0]=='invalido'


def test_el_prompt_solicita_parafrasear_y_la_api_solicita_ids():
    f=_base(); p=ConstruirPasajes(f)
    mensajes=CrearMensajesPorPasajes('¿Qué efecto tiene Fights First?',f,p)
    schema=FormatoRespuestaPorPasajes(f,p)
    assert 'EN TUS PROPIAS PALABRAS' in mensajes[0]['content']
    assert 'evidencia_literal' not in json.dumps(schema)
    assert 'pasaje' in json.dumps(schema)
    assert list(p)==schema['json_schema']['schema']['properties']['afirmaciones']['items']['properties']['pasaje']['enum']


def test_sospecha_por_habilidad_que_no_esta_en_pasaje():
    p={'F1-P1':{'cita':'F1','texto':'This unit has [LETHAL HITS].'}}
    afirmaciones=[{'texto':'La unidad tiene Fights First.', 'fuente':'F1','pasaje':'F1-P1'}]
    alerts=AlertasSoportePorPasajes(afirmaciones,p)
    assert alerts[0]['tipo']=='HabilidadNoPresenteEnPasaje'


def test_integracion_groq_simulado_parafrasea_sin_copiar_literales():
    class Buscador:
        def buscar(self, pregunta, *, ambito, k):
            return [{'id':'evidencia-1','texto':_base()[0]['texto'],
                     'metadata':{'documento':'ejemplo.pdf','pagina':2,
                                 'seccion_candidata':'FIGHTS FIRST','ambito':'reglas_generales',
                                 'seleccion_predeterminada':True,
                                 'riesgos_preindexacion':[]}}]
    def transporte(payload):
        assert payload['response_format']['json_schema']['name']=='respuesta_rag_por_pasajes'
        # El texto NO coincide literalmente con ningún extracto inglés.
        respuesta={'estado':'respondido','afirmaciones':[
            {'texto':'Cuando llega la fase de combate, esta unidad puede luchar antes.',
             'fuente':'F1','pasaje':'F1-P1'}]}
        return {'model':'openai/gpt-oss-20b','choices':[
            {'message':{'content':json.dumps(respuesta)},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':500,'completion_tokens':50,'total_tokens':550}}
    cliente=ClienteGroq(modelo='openai/gpt-oss-20b',api_key='simulada',transporte=transporte)
    r=ResponderPregunta('¿Qué significa Fights First?',buscador=Buscador(),cliente=cliente,k=5)
    assert r['Estado']=='RespuestaConCitas'
    assert 'esta unidad puede luchar antes' in r['Respuesta']
    assert r['AfirmacionesConEvidencia'][0]['pasaje_id']=='F1-P1'
    assert r['EstrategiaCitas']=='PasajesVerificados'


def test_sospecha_silenciosa_se_registra_sin_convertirse_en_nota():
    caso={'id':'q','categoria':'regla_general','pregunta_es':'¿Qué regla concede?',
          'ambito_consulta':'predeterminado','respuesta_referencia':'Fights First',
          '_evidencias_resueltas':[{'ids_aceptados':['id-F1']}],}
    r={'Estado':'RespuestaConCitas','Respuesta':'Fights First [F1]','FuentesEnviadas':1,
       'Fuentes':[{'id':'id-F1','cita':'F1','documento':'doc.pdf','pagina':1}],
       'CitasUsadas':['F1'],'AlertasSoporte':[
         {'afirmacion':1,'tipo':'HabilidadNoPresenteEnPasaje','detalle':'FIGHTS FIRST'}],
       'AfirmacionesConEvidencia':[],'UsoTokens':{'total_tokens':100},
       'EstrategiaCitas':'PasajesVerificados'}
    fila=extraer_fila(caso,r)
    assert fila['sospecha_silenciosa']=='1'
    assert fila['calidad_manual']==''
    assert 'HabilidadNoPresenteEnPasaje' in fila['alertas_soporte']
