"""Regresiones de calidad y coste: no usa red, GPU, Groq real ni reindexación."""
import json

from app.Generacion.ClienteGroq import ClienteGroq
from app.Generacion.AsistenteRAG import ResponderPregunta
from app.Generacion.VerificadorSemantico import (
    AlertasDeterministas, AuditarConGroq, DebeAuditar,
)


class BuscadorFijo:
    def __init__(self, texto):
        self.texto = texto
    def buscar(self, pregunta, *, ambito, k):
        return [{'id': 'evidencia', 'texto': self.texto,
                 'metadata': {'documento': 'core.pdf', 'pagina': 16,
                              'ambito': 'reglas_generales',
                              'seccion_candidata': 'FIGHT',
                              'seleccion_predeterminada': True}}]


def cliente_simulado(frase, *, generacion_tokens=250, auditoria='completa'):
    llamadas = []
    def transporte(payload):
        llamadas.append(payload)
        formato = payload['response_format']['json_schema']['name']
        if formato == 'respuesta_rag_por_pasajes':
            p = payload['response_format']['json_schema']['schema']['properties'][
                'afirmaciones']['items']['properties']['pasaje']['enum'][0]
            obj = {'estado': 'respondido', 'afirmaciones': [
                {'texto': frase, 'fuente': p.split('-')[0], 'pasaje': p}]}
            uso = generacion_tokens
        elif formato == 'auditoria_semantica_rag':
            obj = {'revisiones': [{'indice': 1, 'veredicto': 'respaldada',
                                  'motivo': 'Evidencia compatible'}],
                   'cobertura': auditoria, 'faltantes': ''}
            uso = 200
        else:
            raise AssertionError(formato)
        return {'model': 'openai/gpt-oss-20b',
                'choices': [{'message': {'content': json.dumps(obj)},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': uso-40,
                          'completion_tokens': 40, 'total_tokens': uso}}
    return ClienteGroq(api_key='falsa', transporte=transporte), llamadas


def test_no_certifica_respuesta_de_otra_situacion_aunque_auditor_diga_completa():
    cliente, llamadas = cliente_simulado(
        'Una unidad que ya no es elegible no puede realizar esa acción.')
    r = ResponderPregunta('¿Puede una unidad no trabada realizar Overrun Fight?',
                         buscador=BuscadorFijo('Eligible if unengaged. A unit no longer eligible cannot fight.'),
                         cliente=cliente, auditoria_semantica='auto')
    assert len(llamadas) == 2
    assert r['Estado'] == 'RespuestaRequiereRevision'
    assert r['Motivo'] == 'CoberturaDirectaNoVerificada'
    assert 'ya no es elegible' in r['RespuestaCandidata']
    assert any(x['tipo'] == 'RespuestaIndirectaAPermiso'
               for x in r['AlertasSoporte'])


def test_respuesta_directa_pasa_si_auditoria_acepta_con_citas_validas():
    cliente, llamadas = cliente_simulado(
        'Sí, puede si cumple los requisitos de elegibilidad documentados.')
    r = ResponderPregunta('¿Puede una unidad no trabada realizar Overrun Fight?',
                         buscador=BuscadorFijo('A unit may overrun fight if eligible and unengaged.'),
                         cliente=cliente, auditoria_semantica='auto')
    assert r['Estado'] == 'RespuestaConCitas'
    assert r['Respuesta'].startswith('Sí, puede')
    assert r['FragmentosConsultados'][0]['id'] == r['AfirmacionesConEvidencia'][0]['pasaje_id']
    assert len(llamadas) == 2


def test_auditoria_omitida_no_oculta_la_respuesta_ni_certifica_semantica():
    cliente, llamadas = cliente_simulado(
        'Sí, se permite bajo las condiciones de la regla.', generacion_tokens=3900)
    r = ResponderPregunta('¿Puede una unidad elegible realizar esta acción?',
                         buscador=BuscadorFijo('An eligible unit may perform this action.'),
                         cliente=cliente, auditoria_semantica='auto',
                         limite_tokens_consulta=4600)
    assert len(llamadas) == 1
    assert r['Estado'] == 'RespuestaRequiereRevision'
    assert r['Motivo'] == 'AuditoriaOmitidaPorPresupuesto'
    assert r['Respuesta'].startswith('Sí, se permite')
    assert r['RespuestaCandidata'] == r['Respuesta']
    assert 'no se completó' in r['AdvertenciaAuditoria']
    assert r['RevisionSemanticaPendiente'] is True


def test_no_auditar_lore_simple_ahorra_una_llamada():
    assert not DebeAuditar('¿Cómo fueron seleccionados los guerreros?',
                           [{'texto': 'Por sus méritos'}, {'texto': 'Por su experiencia'}], [])
    assert DebeAuditar('¿Puede esta unidad actuar?', [{'texto':'Sí'}], [])


def test_no_generalizar_este_modelo_a_todos_y_no_omitir_restriccion_cada_objetivo():
    pasajes = {'F1-P1': {'texto': 'This model gains +2 A. Each target unit must be within Engagement Range.',
                          'cita': 'F1'}}
    casos = [
        {'texto': 'Todos los modelos de la unidad reciben +2 A', 'pasaje': 'F1-P1'},
        {'texto': 'El máximo es dos objetivos', 'pasaje': 'F1-P1'},
    ]
    alertas = AlertasDeterministas('Con A=2, ¿cuál es el máximo de objetivos?', casos, pasajes)
    assert any(a['tipo'] == 'SujetoAmplificado' for a in alertas)
    assert any(a['tipo'] == 'RestriccionUniversalPosiblementeOmitida' for a in alertas)
    ok = AlertasDeterministas('Con A=2, ¿cuál es el máximo de objetivos?', [
        {'texto':'Máximo dos; cada objetivo debe estar trabado con el modelo.', 'pasaje':'F1-P1'}], pasajes)
    assert not any(a['tipo'] == 'RestriccionUniversalPosiblementeOmitida' for a in ok)


def test_auditoria_compacta_incluye_pregunta_y_no_duplica_fuente():
    cliente, llamadas = cliente_simulado('Una respuesta corta.')
    fuente = {'cita': 'F1', 'texto': ('A unit may act if eligible. ' * 80),
              'seccion': 'FIGHT'}
    pasaje = {'F1-P1': {'cita': 'F1', 'texto': ('A unit may act if eligible. ' * 40)}}
    auditoria, uso = AuditarConGroq('¿Puede una unidad no trabada actuar?', [
        {'texto': 'Sí, si es elegible.', 'fuente': 'F1', 'pasaje': 'F1-P1'}
    ], [fuente], pasaje, cliente)
    assert auditoria['estado'] == 'revisada'
    assert uso['total_tokens'] == 200
    assert len(llamadas) == 1
    prompt = llamadas[0]['messages'][1]['content']
    assert '¿Puede una unidad no trabada actuar?' in prompt
    assert len(prompt) < 1800
    assert llamadas[0]['max_completion_tokens'] <= 300
