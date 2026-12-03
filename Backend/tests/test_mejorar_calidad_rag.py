"""Regresiones para atribución de reglas, citas y preguntas multifuente.

No usa Groq, PyTorch, ChromaDB ni modifica los índices.
"""
import json
from pathlib import Path

from app.Generacion.AsistenteRAG import (
    CrearMensajes,
    DiagnosticarExtractosNoCoincidentes,
    FuentesConTituloConsultado,
    VerificarCoberturaMinima,
    VerificarRespuestaEstructurada,
)
from app.Recuperacion.RecuperacionMultiAspecto import RecuperacionMultiaspecto
from app.Procesamiento.EvaluadorRecuperacionRAG import BuscadorLexico


def _f(cita, seccion, texto, ambito='reglas_de_faccion'):
    return {'cita': cita, 'id': 'chunk-' + cita, 'documento': 'doc.pdf',
            'pagina': 1, 'seccion': seccion, 'ambito': ambito,
            'version_candidata': '1.1', 'riesgos': [], 'texto': texto}


def test_una_habilidad_nominal_se_detecta_por_titulo_no_por_texto_parecido():
    fuentes = [
        _f('F1', 'INHERITORS OF SIGISMUND UPGRADE',
           'SWORD BRETHREN SQUAD unit only. This unit has Fights First.'),
        _f('F2', 'BLADES OF THE EMPEROR',
           'Each time this unit makes a Charge move its melee attacks have [LETHAL HITS].'),
    ]
    q = '¿Qué habilidad concede Inheritors of Sigismund a una unidad Sword Brethren Squad?'
    assert FuentesConTituloConsultado(q, fuentes) == [
        {'titulo': 'inheritors of sigismund', 'cita': 'F1'}]
    assert VerificarCoberturaMinima(q, fuentes, ['F2']) == 'ReglaNombradaNoCitada'
    assert VerificarCoberturaMinima(q, fuentes, ['F1']) == ''


def test_rechaza_cobertura_multifuente_incompleta():
    fuentes = [
        _f('F1', 'CASTIGATE THE DEMAGOGUES',
           'Your unit’s melee attacks have [PRECISION].'),
        _f('F2', '[PRECISION] 24.28',
           'While resolving attacks made with [PRECISION] weapons, choose one visible CHARACTER.',
           'reglas_generales'),
    ]
    q = '¿Qué habilidad concede Castigate the Demagogues y qué permite esa habilidad según Core Rules?'
    assert VerificarCoberturaMinima(q, fuentes, ['F1']) == 'ParteReglasGeneralesSinCita'
    assert VerificarCoberturaMinima(q, fuentes, ['F1', 'F2']) == ''


def test_instrucciones_indican_cobertura_y_foco_exacto():
    fuentes = [_f('F1', 'INHERITORS OF SIGISMUND UPGRADE',
                  'SWORD BRETHREN SQUAD unit only. This unit has Fights First.')]
    q = '¿Qué habilidad concede Inheritors of Sigismund?'
    mensajes = CrearMensajes(q, fuentes, estructurado=True)
    assert 'ENCABEZADOS DE REGLA' in mensajes[1]['content']
    assert '[F1]' in mensajes[1]['content']
    assert 'no atribuyas a esa habilidad el efecto de otra' in mensajes[0]['content']
    assert 'responde AMBAS' in mensajes[0]['content']


def test_cita_acepta_guiones_tipograficos_pero_no_cambia_la_regla():
    fuente = [_f('F1', 'SAMPLE', 'A unit’s melee attacks have [FIGHTS-FIRST] after charging.')]
    respuesta = {'estado': 'respondido', 'afirmaciones': [
        {'texto': 'Los ataques tienen Fights First.', 'fuente': 'F1',
         'evidencia_literal': "A unit\'s melee attacks have [FIGHTS‐FIRST]"},
    ]}
    assert VerificarRespuestaEstructurada(json.dumps(respuesta), fuente)[0] == 'respondido'
    respuesta['afirmaciones'][0]['evidencia_literal'] = "A unit's melee attacks have [LETHAL HITS]"
    assert VerificarRespuestaEstructurada(json.dumps(respuesta), fuente)[0] == 'invalido'


def test_diagnostico_reporta_extractos_invalidos_por_longitud():
    fuente = [_f('F1', 'SAMPLE', 'The unit gains Fights First.')]
    resp = {'estado': 'respondido', 'afirmaciones': [
        {'texto': 'La unidad gana Fights First.', 'fuente': 'F1', 'evidencia_literal': 'X'}]}
    diagnosticos = DiagnosticarExtractosNoCoincidentes(json.dumps(resp), fuente)
    assert diagnosticos[0]['motivo'] == 'ExtractoInvalido'
    assert diagnosticos[0]['longitud'] == 1


def test_referencia_anaforica_busca_definicion_de_keyword():
    backend = Path(__file__).resolve().parents[1]
    vista = json.loads((backend/'preprocesos'/'VistaRecuperacionRAG.json')
                      .read_text(encoding='utf-8'))
    lexico = BuscadorLexico(vista)

    class Simulado:
        def __init__(self, indice):
            self.lexico = indice
            self.chunks = indice.chunks

        def buscar(self, consulta, *, ambito, k):
            ids = self.lexico.buscar(consulta, ambito=ambito, k=k)
            return [{'id': i, 'texto': self.chunks[i]['texto_original_limpio'],
                     'metadata': self.chunks[i]['metadata']} for i in ids]

    r = RecuperacionMultiaspecto(Simulado(lexico)).buscar(
        '¿Qué habilidad concede Castigate the Demagogues y qué permite esa habilidad según Core Rules?',
        ambito='predeterminado', k=5)
    ids = {c['id'] for c in r}
    assert 'wh40k_v_5b9fd637cf0aedaab22321bd' in ids
    assert 'wh40k_v_453ac9475afe94e94c483dc4' in ids
    assert len(r) <= 5


def test_citas_largas_continuas_y_verificables_no_se_rechazan():
    """Caso real: las citas de Castigate (317) y Precision (575) eran
    correctas pero el límite 300 las rechazaba antes de comprobarlas.
    """
    regla = (
        'CASTIGATE THE DEMAGOGUES\n1CP\nWRATHFUL PROCESSION STRATAGEM\n'
        'There is nowhere that the architects of heresy can hide from the \n'
        'righteous judgement of the Black Templars.\n'
        'WHEN: Fight phase, when a friendly CHAPLAIN unit is selected \n'
        'to fight.\nTARGET: That CHAPLAIN unit.\n'
        'EFFECT: Your unit’s melee attacks have [PRECISION].'
    )
    precision = (
        '[PRECISION] 24.28 \nPrecision attacks can pick high‑value \n'
        'targets out in a crowd. \nWhile resolving attacks made with one \n'
        'or more [PRECISION] weapons, at the \n'
        'start of the Allocation Order step (05.03), \n'
        'if the target unit contains one or more \n'
        'CHARACTER models visible to one or more \n'
        'of the attacking models, the active player \n'
        'can select one allocation group that \n'
        'contains one of those visible CHARACTER \n'
        'models. If they do, until those attacks are \n'
        'resolved, or until that CHARACTER group \n'
        'is destroyed (whichever happens first), \n'
        'that CHARACTER group is the current \n'
        'allocation group.'
    )
    citas = [' '.join(regla.split()), ' '.join(precision.split())]
    assert [len(c) for c in citas] == [317, 575]
    fuentes = [_f('F1', 'CASTIGATE THE DEMAGOGUES', regla),
               _f('F2', '[PRECISION] 24.28', precision, 'reglas_generales')]
    texto = json.dumps({'estado': 'respondido', 'afirmaciones': [
        {'texto': 'Esta estratagema concede Precision.', 'fuente': 'F1',
         'evidencia_literal': citas[0]},
        {'texto': 'Precision permite asignar ataques a un grupo de Character visible.',
         'fuente': 'F2', 'evidencia_literal': citas[1]},
    ]})
    estado, _respuesta, utilizadas, _motivo = VerificarRespuestaEstructurada(texto, fuentes)
    assert estado == 'respondido'
    assert utilizadas == ['F1', 'F2']
    assert DiagnosticarExtractosNoCoincidentes(texto, fuentes) == []


def test_cita_larga_inventada_sigue_rechazada():
    fuente = [_f('F1', 'SAMPLE', 'The unit has Fights First. ' * 40)]
    literal = ('The unit has Fights First. ' * 23).strip() + ' ABSURDO'
    assert len(literal) > 300
    texto = json.dumps({'estado': 'respondido', 'afirmaciones': [
        {'texto': 'La unidad tiene otra regla.', 'fuente': 'F1',
         'evidencia_literal': literal}
    ]})
    estado, _respuesta, _citas, motivo = VerificarRespuestaEstructurada(texto, fuente)
    assert estado == 'invalido'
    assert motivo == 'ExtractoNoCoincideConFuente'


def test_extracto_que_supera_maximo_se_rechaza_aunque_exista():
    literal = 'A' * 801
    fuente = [_f('F1', 'SAMPLE', literal)]
    texto = json.dumps({'estado': 'respondido', 'afirmaciones': [
        {'texto': 'Regla', 'fuente': 'F1', 'evidencia_literal': literal}
    ]})
    estado, _respuesta, _citas, motivo = VerificarRespuestaEstructurada(texto, fuente)
    assert estado == 'invalido'
    assert motivo == 'ExtractoInvalido'
    d = DiagnosticarExtractosNoCoincidentes(texto, fuente)
    assert d[0]['longitud'] == 801
