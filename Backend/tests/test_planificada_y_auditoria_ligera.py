"""Regresión del planificador y del auditor sin internet, GPU ni dependencias nuevas."""
from __future__ import annotations

import json

from app.Generacion.AsistenteRAG import (
    ConstruirPasajesPorRegla, ResponderPregunta,
)
from app.Generacion.ClienteGroq import ClienteGroq
from app.Recuperacion.PlanificadorSemantico import (
    AnalizarConsulta, PlanificarConGroq, RequierePlanModelo,
)
from app.Recuperacion.RecuperacionMultiAspecto import RecuperacionMultiaspecto
from app.Generacion.VerificadorSemantico import DebeAuditar
from evaluacion.EvaluarCalidadRAG import extraer_fila, huella_implementacion


def hallazgo(ident, texto, seccion='WHILE FIGHTING'):
    return {'id': ident, 'texto': texto, 'metadata': {
        'documento': 'core.pdf', 'pagina': 16, 'seleccion_predeterminada': True,
        'seccion_candidata': seccion, 'ambito': 'reglas_generales',
        'riesgos_preindexacion': [],
    }}


class Buscador:
    def __init__(self, *fuentes):
        self.fuentes = list(fuentes)
        self.preguntas = []

    def buscar(self, pregunta, *, ambito, k):
        self.preguntas.append(pregunta)
        return self.fuentes[:k]


def transporte_doble(veredicto='respaldada', cobertura='completa'):
    llamadas = []

    def transporte(payload):
        nombre = payload.get('response_format', {}).get('json_schema', {}).get('name')
        llamadas.append(nombre)
        if nombre == 'respuesta_rag_por_pasajes':
            obj = {'estado': 'respondido', 'afirmaciones': [{
                'texto': 'Se pueden seleccionar dos unidades, ambas trabadas con el modelo.',
                'fuente': 'F1', 'pasaje': 'F1-P1'}]}
        elif nombre == 'auditoria_semantica_rag':
            obj = {'revisiones': [{'indice': 1, 'veredicto': veredicto,
                                   'motivo': 'La condición de trabado está ' +
                                             ('cubierta' if veredicto == 'respaldada' else 'omitida')}],
                   'cobertura': cobertura, 'faltantes': '' if cobertura == 'completa' else 'Unidades trabadas'}
        else:
            raise AssertionError('Llamada a Groq inesperada: ' + str(nombre))
        return {'model': 'openai/gpt-oss-20b', 'choices': [{
            'message': {'content': json.dumps(obj)}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 60, 'completion_tokens': 15, 'total_tokens': 75}}
    return transporte, llamadas


def test_plan_conserva_negacion_y_cantidad_del_usuario():
    p = AnalizarConsulta('¿Puede una unidad sin trabar atacar con A=2?')
    assert p['pregunta_condicional'] is False
    assert p['negaciones_originales'] == ['sin']
    assert p['valores_originales'] == ['2']
    assert p['aspectos'][0]['consulta'].startswith('¿Puede')
    assert RequierePlanModelo(p['pregunta_original'])


def test_planificador_rechaza_reescritura_que_pierde_negacion():
    class Cliente:
        soporta_json_estricto = True
        def generar(self, mensajes, **kwargs):
            return {'texto': json.dumps({'aspectos': [
                {'consulta': 'Can an engaged unit fight?', 'alternativa_ingles': 'engaged fight'}]}),
                'uso': {'total_tokens': 33}}

    q = '¿Puede una unidad sin estar trabada combatir?'
    p, tokens = PlanificarConGroq(q, Cliente())
    assert p['origen'] == 'local'
    assert p['aspectos'][0]['consulta'] == q
    assert tokens['total_tokens'] == 33


def test_planificador_bloquea_cantidades_agregadas():
    class Cliente:
        soporta_json_estricto = True
        def generar(self, mensajes, **kwargs):
            return {'texto': json.dumps({'aspectos': [
                {'consulta': '¿Permite 3 objetivos con A=2?', 'alternativa_ingles': 'three targets'}]}),
                'uso': {}}

    p, _ = PlanificarConGroq('¿Permite A=2 varios objetivos?', Cliente())
    assert p['origen'] == 'local'


def test_pasaje_reune_regla_y_restricciones_sin_cortar_nada():
    texto = ('WHILE FIGHTING. You may select up to A targets. '
             'All selected target units must be within Engagement Range. '
             'RESTRICTIONS: Do not select a model outside Engagement Range.')
    fuente = {'cita': 'F1', 'texto': texto, 'documento': 'core.pdf', 'pagina': 16}
    p = ConstruirPasajesPorRegla([fuente])
    assert len(p) == 1
    assert 'You may select' in p['F1-P1']['texto']
    assert 'RESTRICTIONS:' in p['F1-P1']['texto']


def test_auditor_semantico_bloquea_conclusion_contra_fuente():
    transporte, llamadas = transporte_doble('contradicha', 'incompleta')
    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=transporte)
    buscador = Buscador(hallazgo('x', 'WHILE FIGHTING: You can select as many target units as A. '
                                         'All targets must be in Engagement Range.'))
    r = ResponderPregunta('Con A=2, ¿qué objetivos puedo seleccionar?', buscador=buscador,
                          cliente=cliente, auditoria_semantica='siempre')
    assert r['Estado'] == 'RespuestaRequiereRevision'
    assert 'Se pueden seleccionar' not in r['Respuesta']
    assert 'Se pueden seleccionar' in r['RespuestaCandidata']
    assert r['AuditoriaSemantica']['revisiones'][0]['veredicto'] == 'contradicha'
    assert r['RevisionPrioritaria'] is True
    assert llamadas == ['respuesta_rag_por_pasajes', 'auditoria_semantica_rag']


def test_auditoria_favorable_no_declara_verificacion_independiente():
    transporte, _ = transporte_doble('respaldada', 'completa')
    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=transporte)
    buscador = Buscador(hallazgo('x', 'WHILE FIGHTING: You can select up to A target units. '
                                         'Each must be in Engagement Range.'))
    r = ResponderPregunta('Con A=2, ¿qué objetivos puedo seleccionar?', buscador=buscador,
                          cliente=cliente, auditoria_semantica='siempre')
    assert r['Estado'] == 'RespuestaConCitas'
    assert r['RevisionSemanticaPendiente'] is True
    assert r['AuditoriaSemantica']['cobertura'] == 'completa'


def test_modo_auto_ahorra_llamada_en_consulta_simple():
    transporte, llamadas = transporte_doble()
    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=transporte)
    buscador = Buscador(hallazgo('x', 'WHILE FIGHTING: You can select up to A targets.'))
    r = ResponderPregunta('Describe la regla.', buscador=buscador,
                          cliente=cliente, auditoria_semantica='auto')
    assert r['Estado'] == 'RespuestaConCitas'
    assert llamadas == ['respuesta_rag_por_pasajes']
    assert not DebeAuditar('Describe la regla.', [{'texto': 'Ok'}], [])


def test_csv_guarda_candidata_y_auditoria_de_caso_bloqueado():
    caso = {'id': 'q', 'pregunta_es': '¿Qué regla?', 'ambito_consulta': 'predeterminado',
            'respuesta_referencia': 'Hasta dos.', '_evidencias_resueltas': [
                {'ids_aceptados': ['x']}]}
    salida = {'Estado': 'RespuestaRequiereRevision', 'Respuesta': 'No validada',
              'RespuestaCandidata': 'Candidata', 'Fuentes': [{
                  'id': 'x', 'cita': 'F1', 'documento': 'core.pdf', 'pagina': 16}],
              'CitasUsadas': ['F1'], 'AuditoriaSemantica': {'estado': 'revisada'},
              'UsoTokens': {'total_tokens': 50}, 'UsoTokensAuditoria': {'total_tokens': 25}}
    fila = extraer_fila(caso, salida)
    assert fila['respuesta_candidata'] == 'Candidata'
    assert fila['sospecha_silenciosa'] == '1'
    assert fila['tokens_totales'] == '75'


def test_implementacion_huella_incluye_modulos_ligeros(tmp_path):
    from evaluacion.EvaluarCalidadRAG import ARCHIVOS_IMPLEMENTACION
    for rel in ARCHIVOS_IMPLEMENTACION:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('constante')
    extra = tmp_path / 'app/Generacion/VerificadorSemantico.py'
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text('v1')
    primera = huella_implementacion(tmp_path)
    extra.write_text('v2')
    assert primera != huella_implementacion(tmp_path)


def test_reescritura_inglesa_aporta_evidencia_sin_reemplazar_pregunta_original():
    class Cliente:
        soporta_json_estricto = True
        def generar(self, mensajes, **kwargs):
            return {'texto': json.dumps({'aspectos': [{
                'consulta': 'Can an unengaged unit perform an Overrun Fight?',
                'alternativa_ingles': 'unengaged unit overrun fight eligible if',
            }]}), 'uso': {'total_tokens': 20}, 'finalizacion': 'stop'}

    class Recuperador:
        candidatos = 10
        def __init__(self):
            self.queries = []
        def buscar(self, pregunta, *, ambito, k):
            self.queries.append(pregunta)
            if pregunta.startswith('¿Puede'):
                return [hallazgo('faq', 'FAQ: no se permite si no es elegible.')]
            return [hallazgo('base', 'OVERRUN FIGHT: An unengaged unit is eligible.')]

    pregunta = '¿Puede una unidad no trabada realizar Overrun Fight?'
    plan, _ = PlanificarConGroq(pregunta, Cliente())
    assert plan['origen'] == 'groq'
    base = Recuperador()
    resultados = RecuperacionMultiaspecto(base).buscar_con_plan(
        pregunta, plan=plan, k=5)
    assert 'base' in [r['id'] for r in resultados]
    assert base.queries[0] == pregunta
    assert len(resultados) <= 5


def test_numeros_de_pregunta_no_son_falsos_positivos_de_pasaje():
    from app.Generacion.AsistenteRAG import AlertasSoportePorPasajes
    pasajes = {'F1-P1': {'cita': 'F1', 'texto': 'May select up to A target units.'}}
    afirmacion = [{'texto': 'Con A=2 puede escoger hasta 2 unidades.',
                   'fuente': 'F1', 'pasaje': 'F1-P1'}]
    alertas = AlertasSoportePorPasajes(afirmacion, pasajes,
                                      'Si el arma tiene A=2, ¿cuántas unidades selecciona?')
    assert not [x for x in alertas if x['tipo'] == 'NumeroNoPresenteEnPasaje']
    afirmacion[0]['texto'] = 'Con A=2 puede escoger hasta 9 unidades.'
    alertas = AlertasSoportePorPasajes(afirmacion, pasajes,
                                      'Si el arma tiene A=2, ¿cuántas unidades selecciona?')
    assert any(x['tipo'] == 'NumeroNoPresenteEnPasaje' and x['detalle'] == '9'
               for x in alertas)


def test_auditor_contrasta_fuente_general_y_faq_sin_modelos_nuevos():
    from app.Generacion.VerificadorSemantico import AuditarConGroq
    from app.Generacion.AsistenteRAG import ConstruirPasajesPorRegla
    contenidos = []
    def transporte(payload):
        if payload['response_format']['json_schema']['name'] != 'auditoria_semantica_rag':
            raise AssertionError('Solo se esperaba la auditoría')
        contenidos.append(payload['messages'][1]['content'])
        return {'model': 'openai/gpt-oss-20b', 'choices': [{
            'message': {'content': json.dumps({
                'revisiones': [{'indice': 1, 'veredicto': 'parcial',
                                'motivo': 'La FAQ solo cubre una excepción'}],
                'cobertura': 'incompleta',
                'faltantes': 'Falta la regla general'} )},
            'finish_reason': 'stop'}],
            'usage': {'total_tokens': 80}}
    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=transporte)
    fuentes = [
        {'cita': 'F1', 'texto': 'FAQ: If a unit is no longer eligible, it cannot fight.',
         'documento': 'faq.pdf', 'pagina': 1, 'seccion': 'FAQ'},
        {'cita': 'F2', 'texto': 'GENERAL: An unengaged unit can fight if it is eligible.',
         'documento': 'core.pdf', 'pagina': 2, 'seccion': 'ELIGIBILITY'}]
    pasajes = ConstruirPasajesPorRegla(fuentes)
    afirmaciones = [{'texto': 'Una unidad no trabada nunca puede combatir.',
                     'fuente': 'F1', 'pasaje': 'F1-P1'}]
    veredicto, _ = AuditarConGroq('¿Puede combatir una unidad no trabada?', afirmaciones,
                                 fuentes, pasajes, cliente)
    assert veredicto['cobertura'] == 'incompleta'
    assert 'GENERAL: An unengaged unit can fight' in contenidos[0]
    assert 'FAQ: If a unit is no longer eligible' in contenidos[0]
