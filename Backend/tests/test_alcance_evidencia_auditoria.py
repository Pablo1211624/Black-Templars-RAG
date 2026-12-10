"""Regresiones sin API: alcance del beneficiario y pasajes íntegros en auditoría.

No usa respuestas de referencia del banco como instrucciones del generador.
"""
from __future__ import annotations

import json
import pytest

from app.Generacion.AsistenteRAG import ResponderPregunta
from app.Generacion.ClienteGroq import ClienteGroq
from app.Generacion.ContratoRespuesta import AlertasContrato
from app.Generacion.VerificadorSemantico import AuditarConGroq, DebeAuditar

AURA = ("CONSECRATING AURA. Adeptus Astartes model only. "
        "Models in the bearers unit have a 5+ invulnerable save.")
EGRESS = ("UNCOMPROMISING EGRESS GODHAMMER ASSAULT FORCE - STRATEGIC PLOY "
          "STRATAGEM Little can threaten to overwhelm the venerable Land Raider. "
          "Its multiple, hydraulically augmented assault ramps slam into closing "
          "aggressors, enabling its deadly cargo to deploy quickly. "
          "WHEN: Your Movement phase. TARGET: One Land Raider model from your "
          "army that has not been selected to move this phase. EFFECT: One "
          "Adeptus Astartes unit embarked within your Land Raider can disembark. "
          'When doing so, models in that unit can be set up anywhere on the '
          'battlefield wholly within 6" of your Land Raider and can be set '
          'up within Engagement Range of one or more enemy units.')
DISEMBARK = ("DISEMBARK MOVE 18.04 SET-UP DISTANCE: Rapid/Tactical Disembark: 3\" "
            "- Combat Disembark: 6\". ELIGIBLE IF: All of the following apply: "
            "Your unit was embarked in a transport; it did not embark this phase; "
            "that transport has not made an advance or fall-back move. "
            "BEFORE MOVING: Select disembark mode: Rapid, Tactical or Combat. "
            "Combat disembark: Make a hazard roll for each model in your unit.")
HEKHTUR = ("If your Canis Rex model is destroyed, this model is treated as a "
           "model disembarking from a destroyed TRANSPORT and must perform an "
           "Emergency Disembarkation. Your Canis Rex model/unit is not "
           "considered to be destroyed or to have left the battlefield until "
           "Sir Hekhtur is also destroyed.")


def _alertas(pregunta, respuesta, fuente=AURA):
    return AlertasContrato(pregunta, [
        {'texto': respuesta, 'fuente': 'F1', 'pasaje': 'F1-P1',
         'funcion': 'respuesta', 'sujeto': 'Consecrating Aura'}],
        {'F1-P1': {'cita': 'F1', 'texto': fuente}})


def test_beneficiarios_no_son_solamente_usuarios_de_la_mejora():
    malas = (
        'Los modelos Adeptus Astartes que llevan Consecrating Aura tienen salvación 5+.',
        'El modelo portador recibe la salvación invulnerable de 5+.',
    )
    for r in malas:
        tipos = {a['tipo'] for a in _alertas('¿A quién beneficia Consecrating Aura?', r)}
        assert 'AlcanceBeneficiariosNoPreservado' in tipos


def test_alcance_correcto_no_activa_falsa_alerta():
    r = 'Todos los modelos de la unidad del portador obtienen una salvación invulnerable de 5+.'
    assert not any(x['tipo'] == 'AlcanceBeneficiariosNoPreservado'
                   for x in _alertas('¿A quién beneficia Consecrating Aura?', r))
    assert not any(x['tipo'] == 'AlcanceBeneficiariosNoPreservado'
                   for x in _alertas('¿A quién beneficia Consecrating Aura?',
                                     'Todos los modelos de su unidad obtienen invulnerable 5+.'))
    # No revisar el sujeto si solo se consulta el valor, no los beneficiarios.
    assert not any(x['tipo'] == 'AlcanceBeneficiariosNoPreservado'
                   for x in _alertas('¿De cuánto es la salvación invulnerable?', 'Es 5+.'))


def test_pregunta_con_acento_y_beneficiarios_se_audita():
    assert DebeAuditar('¿A quién beneficia esta mejora y cuánto es?', [], [])


class _Espia:
    soporta_json_estricto = True
    def __init__(self):
        self.pedido = None
    def generar(self, mensajes, *, max_tokens, formato_respuesta):
        self.pedido = json.loads(mensajes[1]['content'])
        n = len(self.pedido['afirmaciones'])
        return {'texto': json.dumps({
            'revisiones': [{'indice': i, 'veredicto': 'respaldada', 'motivo': 'ok'}
                           for i in range(1, n + 1)],
            'cobertura': 'completa', 'faltantes': ''}),
            'uso': {'total_tokens': 300}, 'finalizacion': 'stop'}


def test_auditoria_no_trunca_condiciones_criticas_por_numero_de_afirmaciones():
    # Tres afirmaciones, DOS pasajes: el original recortaba cada uno a 370
    # caracteres, haciendo que el auditor afirmara que «6\"» no aparecía.
    cliente = _Espia()
    afirmaciones = [
        {'fuente': 'F1', 'pasaje': 'F1-P1',
         'texto': 'Permite desembarcar completamente dentro de 6 pulgadas y en Engagement Range.'},
        {'fuente': 'F1', 'pasaje': 'F1-P1',
         'texto': 'Un Land Raider que aún no se seleccionó para mover es el objetivo.'},
        {'fuente': 'F2', 'pasaje': 'F2-P1',
         'texto': 'El desembarco normal usa distancias y modos específicos.'},
    ]
    pasajes = {'F1-P1': {'cita': 'F1', 'texto': EGRESS},
               'F2-P1': {'cita': 'F2', 'texto': DISEMBARK}}
    fuentes = [{'cita': 'F1', 'texto': EGRESS}, {'cita': 'F2', 'texto': DISEMBARK}]
    audit, _ = AuditarConGroq('¿En qué se diferencia el desembarco autorizado del habitual?',
                            afirmaciones, fuentes, pasajes, cliente)
    assert audit['estado'] == 'revisada'
    assert len(cliente.pedido['pasajes']) == 2
    evidencia = cliente.pedido['pasajes']['F1-P1']
    assert 'has not been selected to move this phase' in evidencia
    assert 'wholly within 6"' in evidencia
    assert 'within Engagement Range' in evidencia
    assert 'pasajes_recortados' not in cliente.pedido


def test_auditoria_conserva_negacion_y_hasta_que():
    cliente = _Espia()
    AuditarConGroq('¿Cuándo se considera destruido Canis Rex?', [
        {'fuente': 'F1','pasaje': 'F1-P1',
         'texto': 'Canis Rex no se considera destruido hasta la destrucción de Sir Hekhtur.'}],
        [{'cita': 'F1', 'texto': HEKHTUR}],
        {'F1-P1': {'cita': 'F1', 'texto': HEKHTUR}}, cliente)
    evidencia = cliente.pedido['pasajes']['F1-P1']
    assert 'not considered to be destroyed' in evidencia
    assert 'until Sir Hekhtur is also destroyed' in evidencia


class _BuscadorAura:
    def buscar(self, pregunta, *, k, ambito):
        return [{'id': 'aura', 'texto': AURA,
                 'metadata': {'documento': 'codex.pdf', 'pagina': 57,
                              'seleccion_predeterminada': True,
                              'seccion_candidata': 'CONSECRATING AURA'}}]


def test_error_de_alcance_no_pasa_como_respuesta_con_citas_ni_sin_auditoria():
    def transporte(payload):
        esquema = payload['response_format']['json_schema']
        assert esquema['name'] == 'respuesta_rag_por_pasajes'
        campos = esquema['schema']['properties']['afirmaciones']['items']['properties']
        assert 'funcion' in campos
        pid = campos['pasaje']['enum'][0]
        contenido = {'estado': 'respondido', 'afirmaciones': [
            {'texto': 'Los modelos Adeptus Astartes que llevan Consecrating Aura tienen salvación 5+.',
             'fuente': 'F1', 'pasaje': pid, 'funcion': 'respuesta', 'sujeto': 'modelos que la llevan'}]}
        return {'model': 'openai/gpt-oss-20b',
                'choices': [{'message': {'content': json.dumps(contenido)},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 200, 'completion_tokens': 80,
                          'total_tokens': 280}}
    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=transporte)
    respuesta = ResponderPregunta('¿A quién beneficia Consecrating Aura y de cuánto es?',
                                 buscador=_BuscadorAura(), cliente=cliente,
                                 auditoria_semantica='no')
    assert respuesta['Estado'] == 'RespuestaRequiereRevision'
    assert any(a['tipo'] == 'AlcanceBeneficiariosNoPreservado'
               for a in respuesta['AlertasSoporte'])
    assert respuesta['RespuestaCandidata']


@pytest.mark.parametrize('faltantes', ['', 'No hay afirmaciones faltantes respecto a la pregunta.'])
def test_auditoria_incoherente_no_se_acepta_como_veredicto_valido(faltantes):
    class _Incoherente(_Espia):
        def generar(self, mensajes, *, max_tokens, formato_respuesta):
            return {'texto': json.dumps({
                'revisiones': [{'indice': 1, 'veredicto': 'respaldada', 'motivo': 'ok'}],
                'cobertura': 'incompleta', 'faltantes': faltantes}),
                'finalizacion': 'stop', 'uso': {}}
    auditoria, _ = AuditarConGroq('¿Cuándo se considera destruido Canis Rex?',
        [{'fuente': 'F1', 'pasaje': 'F1-P1', 'texto': 'No se considera destruido hasta X.'}],
        [{'cita': 'F1', 'texto': HEKHTUR}],
        {'F1-P1': {'cita': 'F1', 'texto': HEKHTUR}}, _Incoherente())
    assert auditoria['estado'] == 'no_valida'
    assert auditoria['motivo_no_valida'] == 'CoberturaInconsistente'
