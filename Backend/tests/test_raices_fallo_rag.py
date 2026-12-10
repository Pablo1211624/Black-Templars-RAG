"""Pruebas de causas raíz observadas en evaluación independiente de 100 casos.

Sintéticas: no dependen de Groq, GPU, índices ni respuestas reales del banco.
"""
import csv
import json
from pathlib import Path

from app.Generacion.AsistenteRAG import (
    AlertasCoberturaPregunta, AlertasSoportePorPasajes, ResponderPregunta,
)
from app.Generacion.ClienteGroq import ClienteGroq
from app.Recuperacion.RecuperacionMultiAspecto import RecuperacionMultiaspecto
from evaluacion.EvaluarCalidadRAG import (
    CAMPOS, CAMPOS_ANTERIORES, alertas_comparacion_referencia,
    huella_implementacion, leer_csv,
)


def _hallazgo(ident, nombre, texto, ambito='reglas_de_faccion'):
    return {'id': ident, 'texto': texto, 'metadata': {
        'documento': 'ejemplo.pdf', 'pagina': 2, 'seccion_candidata': nombre,
        'ambito': ambito, 'seleccion_predeterminada': True,
        'riesgos_preindexacion': [],
    }}


def test_deteccion_habilidades_no_confuente_anti_con_palabra_espanola():
    pasajes = {'F1-P1': {'texto': 'Declare how many attacks are assigned to each target.'}}
    a = [{'texto': 'Se debe declarar cuántos ataques, garantizando un ataque a cada objetivo.',
          'pasaje': 'F1-P1'}]
    assert not [x for x in AlertasSoportePorPasajes(a, pasajes)
                if x['tipo'] == 'HabilidadNoPresenteEnPasaje']


def test_detecta_habilidad_que_no_esta_en_pasaje_sin_coincidencia_subcadena():
    pasajes = {'F1-P1': {'texto': 'Your attacks have [LETHAL HITS].'}}
    a = [{'texto': 'Esta unidad tiene Fights First.', 'pasaje': 'F1-P1'}]
    assert any(x['tipo'] == 'HabilidadNoPresenteEnPasaje'
               for x in AlertasSoportePorPasajes(a, pasajes))


def test_cobertura_de_titulo_no_se_convierte_en_rechazo_automatico():
    registros = [_hallazgo('a', 'INHERITORS OF SIGISMUND UPGRADE',
                           'This model has [LETHAL HITS].'),
                 _hallazgo('b', 'OTHER RULE', 'This model has Fights First.')]

    class Buscador:
        def buscar(self, *args, **kwargs):
            return registros

    def mock_transport(_payload):
        data = {'estado': 'respondido', 'afirmaciones': [
            {'texto': 'El modelo tiene Fights First.', 'fuente': 'F2', 'pasaje': 'F2-P1'}]}
        return {'model': 'openai/gpt-oss-20b',
                'choices': [{'message': {'content': json.dumps(data)}, 'finish_reason': 'stop'}],
                'usage': {'total_tokens': 50}}

    cliente = ClienteGroq(modelo='openai/gpt-oss-20b', api_key='simulada', transporte=mock_transport)
    resultado = ResponderPregunta('¿Qué concede Inheritors of Sigismund?',
                                  buscador=Buscador(), cliente=cliente)
    assert resultado['Estado'] == 'RespuestaConCitas'
    assert resultado['RevisionSemanticaPendiente'] is True
    assert resultado['RevisionPrioritaria'] is True
    assert any(a['tipo'] == 'ReglaNombradaNoCitada' for a in resultado['AlertasSoporte'])
    # La respuesta existe para auditoría, pero no se considera semánticamente certificada.


def test_una_fuente_puede_cubrir_dos_aspectos_sin_falsa_alerta():
    fuentes = [{'cita':'F1','id':'a','seccion':'STEEL FONT','ambito':'reglas_de_faccion'}]
    respuesta = ('En la fase de mando devuelve un modelo Bodyguard destruido. '
                 'El portador debe ser un Terminator de Adeptus Astartes. [F1]')
    a = AlertasCoberturaPregunta(
        '¿Qué recupera Steel Font en tu fase de mando y qué requisito tiene el portador?',
        fuentes, ['F1'], respuesta)
    assert not any(x['tipo'] == 'CoberturaMultiaspectoPorRevisar' for x in a)


def test_busqueda_de_aspectos_aprovecha_hibrido_por_parte_y_prefiere_definicion():
    ajeno = _hallazgo('z','OTHER STRATAGEM','Other stratagem mention [PRECISION].')
    primero = _hallazgo('a','CASTIGATE THE DEMAGOGUES',
                        'EFFECT: Your melee attacks have [PRECISION].')
    core = _hallazgo('b','[PRECISION] 24.28',
                     '[PRECISION] can allocate attacks to a visible CHARACTER.', 'reglas_generales')

    class Buscador:
        candidatos = 50
        def __init__(self):
            self.queries = []
        def buscar(self, consulta, *, ambito, k):
            self.queries.append(consulta)
            if consulta.startswith('¿Qué habilidad concede'):
                return [ajeno, primero][:k]
            if 'esa habilidad' in consulta:
                return [ajeno, core][:k]
            return [ajeno, primero][:k]

    b = Buscador()
    salida = RecuperacionMultiaspecto(b).buscar(
        '¿Qué habilidad concede Castigate the Demagogues y qué permite esa habilidad según Core Rules?', k=5)
    assert [v['id'] for v in salida[:2]] == ['a','b']
    assert len(b.queries) == 3
    assert '[PRECISION]' in b.queries[-1]


def test_auditoria_compara_con_referencia_solo_despues_de_generar():
    avisos = alertas_comparacion_referencia(
        '¿Qué regla?','Permite [CLEAVE 1] o [PRECISION].',
        'Permite [LETHAL HITS] o [SUSTAINED HITS 1].')
    assert any(a['tipo'] == 'KeywordDeReferenciaNoMencionada' for a in avisos)


def test_detecta_unidad_con_cantidad_distinta_a_la_referencia():
    a = alertas_comparacion_referencia('', 'Como máximo dos unidades.',
                                       'Como máximo una sola unidad.')
    assert any(x['tipo'] == 'CantidadPosiblementeContradictoria' for x in a)


def test_no_determina_fallo_si_incluye_valor_intermedio_y_resultado_correcto():
    a = alertas_comparacion_referencia('', 'Se obtienen dos dados extra.',
                                       'Gana 1 dado extra por cinco modelos y 2 dados si hay diez.')
    assert not any(x['tipo'] == 'CantidadPosiblementeContradictoria' for x in a)


def test_version_de_codigo_es_parte_de_la_identidad_del_experimento(tmp_path):
    for rel in ('evaluacion/EvaluarCalidadRAG.py', 'app/Generacion/AsistenteRAG.py',
                'app/Generacion/ClienteGroq.py',
                'app/Recuperacion/RecuperacionMultiAspecto.py',
                'app/Recuperacion/RecuperadorHibrido.py',
                'app/Recuperacion/ConsultasMultilingue.py',
                'app/Recuperacion/RerankerLocal.py'):
        archivo = tmp_path / rel
        archivo.parent.mkdir(parents=True, exist_ok=True)
        archivo.write_text('primera-version')
    a = huella_implementacion(tmp_path)
    (tmp_path/'app/Generacion/AsistenteRAG.py').write_text('segunda-version')
    b = huella_implementacion(tmp_path)
    assert a != b


def test_csv_historico_sigue_siendo_legible_sin_reprocesar(tmp_path):
    p = tmp_path/'historico.csv'
    with p.open('w', newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CAMPOS_ANTERIORES)
        writer.writeheader()
        writer.writerow({k: '' for k in CAMPOS_ANTERIORES} | {'id':'antiguo'})
    assert leer_csv(p)[0]['id'] == 'antiguo'
    assert len(CAMPOS) > len(CAMPOS_ANTERIORES)
