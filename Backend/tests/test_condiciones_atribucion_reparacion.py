"""Regresiones genéricas: disyunciones, auditoría inválida, alcance y presupuesto.

Sin red, claves reales, nuevas dependencias ni preguntas memorizadas.
"""
import json

from app.Generacion.ClienteGroq import ClienteGroq
from app.Generacion.AsistenteRAG import ResponderPregunta
from app.Generacion.VerificadorSemantico import (
    AlertasDeterministas, DebeAuditar, AuditarConGroq,
)


class BuscadorFijo:
    def __init__(self, textos):
        self.textos = textos
    def buscar(self, pregunta, *, ambito, k):
        return [
            {'id': f'parte-{i}', 'texto': t,
             'metadata': {'documento': f'archivo{i}.pdf', 'pagina': i + 1,
                          'seccion_candidata': 'Regla',
                          'ambito': 'reglas_generales',
                          'seleccion_predeterminada': True}}
            for i, t in enumerate(self.textos[:k])
        ]


def cliente_doble(candidato, auditoria=None, reparacion=None, tokens=230):
    llamadas = []
    def transporte(payload):
        llamadas.append(payload)
        tipo = payload['response_format']['json_schema']['name']
        if tipo == 'respuesta_rag_por_pasajes':
            lista = reparacion if len(llamadas) >= 3 and reparacion is not None else candidato
            enum = payload['response_format']['json_schema']['schema']['properties']['afirmaciones']['items']['properties']['pasaje']['enum']
            afirmaciones = [
                {'texto': texto, 'fuente': enum[id_idx].split('-')[0],
                 'pasaje': enum[id_idx]}
                for texto, id_idx in lista
            ]
            obj = {'estado': 'respondido', 'afirmaciones': afirmaciones}
        elif tipo == 'auditoria_semantica_rag':
            obj = auditoria or {
                'revisiones': [{'indice': i+1, 'veredicto': 'respaldada',
                                'motivo': 'Respaldada'} for i in range(len(candidato))],
                'cobertura': 'completa', 'faltantes': ''}
        else:
            raise AssertionError(tipo)
        return {'model': 'openai/gpt-oss-20b',
                'choices': [{'message': {'content': json.dumps(obj)}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': tokens-35, 'completion_tokens': 35,
                          'total_tokens': tokens}}
    return ClienteGroq(api_key='fake', transporte=transporte), llamadas


def test_or_en_elegibilidad_no_implica_que_ambas_ramas_sean_obligatorias():
    fuente = 'OVERRUN FIGHT ELIGIBLE IF: Your unit is unengaged, or was unengaged at the start of the Fight step but became engaged. EFFECT: It fights.'
    pasajes = {'F1-P1': {'texto': fuente, 'cita': 'F1'}}
    mala = [{'texto': 'Sí, puede siempre que haya estado no trabada al comenzar el paso.',
             'fuente': 'F1', 'pasaje': 'F1-P1'}]
    alerta = AlertasDeterministas('¿Puede una unidad no trabada realizar esta acción?', mala, pasajes)
    assert any(a['tipo'] == 'AlternativaPosiblementeConvertidaEnRequisito' for a in alerta)
    buena = [{'texto': 'Sí. Puede si está no trabada, o si estaba no trabada al comenzar el paso y después quedó trabada.',
              'fuente': 'F1', 'pasaje': 'F1-P1'}]
    assert not any(a['tipo'] == 'AlternativaPosiblementeConvertidaEnRequisito'
                   for a in AlertasDeterministas('¿Puede una unidad no trabada realizar esta acción?', buena, pasajes))


def test_descripcion_con_afirmaciones_de_dos_fuentes_requiere_revision():
    claims = [{'texto': 'Los guerreros son elegidos por su valor', 'fuente': 'F1'},
              {'texto': 'Además requieren un juramento', 'fuente': 'F2'}]
    assert DebeAuditar('¿Cómo se elige a los guerreros?', claims, [])
    assert not DebeAuditar('¿Cómo se elige a los guerreros?', claims[:1], [])


def test_auditoria_sin_json_valido_nunca_equivale_a_aprobacion():
    fuente = 'An unengaged unit may act during the fight step.'
    cliente, llamadas = cliente_doble(
        [('Sí, una unidad no trabada puede actuar.', 0)],
        auditoria={'revisiones': [], 'cobertura': 'completa', 'faltantes': ''})
    r = ResponderPregunta('¿Puede una unidad no trabada actuar?',
                         buscador=BuscadorFijo([fuente]),
                         cliente=cliente, auditoria_semantica='auto')
    assert len(llamadas) == 2
    assert r['Estado'] == 'RespuestaRequiereRevision'
    assert r['Motivo'] == 'AuditoriaNoValida'
    assert r['RespuestaCandidata'].startswith('Sí,')


def test_reparacion_unica_bajo_cuota_corrige_alternativa_no_universal():
    fuente = ('OVERRUN FIGHT ELIGIBLE IF: Your unit is unengaged, or was unengaged '
              'at the start of the Fight step but became engaged during the Fight phase. '
              'EFFECT: Your unit fights.')
    cliente, llamadas = cliente_doble(
        [('Sí, puede, siempre que estuviera no trabada al inicio del paso.', 0)],
        auditoria={'revisiones': [{'indice': 1, 'veredicto': 'parcial', 'motivo': 'Ignora OR'}],
                   'cobertura': 'incompleta', 'faltantes': 'Hay dos alternativas.'},
        reparacion=[('Sí, puede si está no trabada, o si comenzó el paso no trabada y luego quedó trabada.', 0)],
        tokens=230)
    r = ResponderPregunta('¿Puede una unidad no trabada realizar Overrun Fight?',
                         buscador=BuscadorFijo([fuente]), cliente=cliente,
                         auditoria_semantica='auto', limite_tokens_consulta=4600)
    assert len(llamadas) == 3
    assert r['Estado'] == 'RespuestaConCitas'
    assert r['ReparacionAplicada'] is True
    assert 'o si comenzó' in r['Respuesta']
    assert r['PresupuestoTokens']['tokens_registrados'] <= 4600


def test_respuesta_de_otro_supuesto_con_fallo_semantico_no_se_publca_como_valida():
    fuente = 'ELIGIBLE IF: A friendly unengaged unit or a unit that was unengaged at phase start. EFFECT: It may move.'
    cliente, _ = cliente_doble(
        [('Una unidad que perdió elegibilidad no puede mover.', 0)],
        auditoria={'revisiones': [{'indice': 1, 'veredicto': 'contradicha',
                                  'motivo': 'No responde sobre unidad no trabada'}],
                   'cobertura': 'incompleta', 'faltantes': 'La premisa es distinta.'})
    r = ResponderPregunta('¿Puede una unidad no trabada mover?', buscador=BuscadorFijo([fuente]),
                         cliente=cliente, auditoria_semantica='auto')
    assert r['Estado'] == 'RespuestaRequiereRevision'
    assert r['RevisionSemanticaPendiente'] is True


def test_condicion_de_otra_fuente_no_se_acepta_sin_auditoria_y_se_puede_eliminar():
    """El mecanismo funciona sin listas de nombres concretos de Warhammer."""
    regla_a = ('VETERAN GUARD. The Marshal selects veterans for exceptional deeds '
               'and raises them to his personal guard.')
    regla_b = ('JUNIOR TRAINEES. Surviving junior trainees, if deemed worthy by '
               'the officers, may become fully inducted trainees.')
    cliente, llamadas = cliente_doble(
        [('Los veteranos son elegidos por el Marshal por hazañas excepcionales.', 0),
         ('Para ser elegidos, los veteranos necesitan aprobación de los oficiales.', 1)],
        auditoria={'revisiones': [
            {'indice': 1, 'veredicto': 'respaldada', 'motivo': 'Aprobada'},
            {'indice': 2, 'veredicto': 'parcial', 'motivo': 'Esa condición es de los trainees'}],
            'cobertura': 'incompleta', 'faltantes': 'La segunda afirmación cambia de sujeto.'},
        reparacion=[('El Marshal escoge veteranos por hazañas excepcionales.', 0)])
    resultado = ResponderPregunta('¿Cómo son elegidos los veteranos?',
                                buscador=BuscadorFijo([regla_a, regla_b]),
                                cliente=cliente, auditoria_semantica='auto',
                                limite_tokens_consulta=4600)
    assert len(llamadas) == 3
    assert resultado['ReparacionAplicada'] is True
    assert resultado['Estado'] == 'RespuestaConCitas'
    assert 'aprobación de los oficiales' not in resultado['Respuesta']
    assert resultado['CitasUsadas'] == ['F1']
    assert resultado['PresupuestoTokens']['tokens_registrados'] <= 4600
