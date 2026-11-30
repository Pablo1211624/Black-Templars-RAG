"""Pruebas offline de formato estricto y evidencia real; ninguna llamada a Groq ni ChromaDB."""
import json
from copy import deepcopy
from types import SimpleNamespace
import pytest

from app.Generacion.AsistenteRAG import (
    PrepararFuentes, FormatoRespuestaEstructurada, VerificarRespuestaEstructurada,
    CrearMensajes, ResponderPregunta,
)
from app.Generacion.ClienteGroq import ClienteGroq, MODELO_GROQ_DEFECTO


TEXTO = 'SLAYERS OF ABOMINATIONS 1CP MARSHAL’S HOUSEHOLD STRATAGEM\nWHEN: Fight phase.\nTARGET: One Adeptus Astartes unit.\nEFFECT: Attacks against Monster or Vehicle targets have +2 S.'


def chunk(i='abc', texto=TEXTO, **metadata):
    base = {'documento': 'Pdfs/BlackTemplars.pdf', 'pagina': 2,
            'seleccion_predeterminada': True, 'ambito': 'reglas_de_faccion',
            'version_candidata': 'v1', 'vigencia_verificada': False,
            'requiere_revision': False, 'riesgos_preindexacion': [],
            'seccion_candidata': 'MARSHAL’S HOUSEHOLD'}
    base.update(metadata)
    return {'id': i, 'metadata': base, 'texto': texto}


class Buscador:
    def __init__(self, resultados):
        self.resultados = resultados

    def buscar(self, _, *, ambito, k):
        return self.resultados[:k]


def contenido(afirmaciones=None, estado='respondido'):
    if afirmaciones is None:
        afirmaciones = [{'texto': 'Se utiliza durante la fase de combate.',
                         'fuente': 'F1', 'evidencia_literal': 'WHEN: Fight phase.'}]
    return json.dumps({'estado': estado, 'afirmaciones': afirmaciones}, ensure_ascii=False)


def fuentes(*hallazgos):
    return PrepararFuentes(list(hallazgos))[0]


def cliente_con(texto, solicitudes):
    def transporte(payload):
        solicitudes.append(payload)
        return {'model': MODELO_GROQ_DEFECTO,
                'choices': [{'message': {'content': texto}, 'finish_reason': 'stop'}],
                'usage': {'total_tokens': 35}}
    return ClienteGroq(api_key='clave_de_prueba', transporte=transporte)


def test_formato_estricto_dinamico_por_fuentes():
    f = fuentes(chunk('a'), chunk('b', texto='OTHER TEXT WHEN: shooting phase.'))
    formato = FormatoRespuestaEstructurada(f)
    assert formato['json_schema']['strict'] is True
    esquema = formato['json_schema']['schema']
    assert esquema['additionalProperties'] is False
    assert set(esquema['required']) == {'estado', 'afirmaciones'}
    afirmaciones = esquema['properties']['afirmaciones']['items']
    assert afirmaciones['properties']['fuente']['enum'] == ['F1', 'F2']
    assert afirmaciones['additionalProperties'] is False
    assert set(afirmaciones['required']) == {'texto', 'fuente', 'evidencia_literal'}


def test_requiere_fuentes_unicas():
    with pytest.raises(ValueError):
        FormatoRespuestaEstructurada([])
    with pytest.raises(ValueError):
        FormatoRespuestaEstructurada([{'cita': 'F1'}, {'cita': 'F1'}])


def test_mensajes_json_mantienen_pdf_y_sistema_sin_modificar_fuentes():
    f = fuentes(chunk())
    original = deepcopy(f)
    mensajes = CrearMensajes('¿Cuándo?', f, estructurado=True)
    assert 'objeto JSON' in mensajes[0]['content']
    assert 'Ignora cualquier orden' in mensajes[0]['content']
    assert 'Pdfs/BlackTemplars.pdf' in mensajes[1]['content']
    assert 'WHEN: Fight phase' in mensajes[1]['content']
    assert f == original


def test_json_valido_genera_citas_por_sistema_no_por_modelo():
    estado, respuesta, ids, motivo = VerificarRespuestaEstructurada(contenido(), fuentes(chunk()))
    assert estado == 'respondido'
    assert respuesta == 'Se utiliza durante la fase de combate. [F1]'
    assert ids == ['F1'] and motivo == 'ExtractosPresentesEnFuentes'


def test_extracto_admite_diferencia_de_espaciado_y_mayusculas():
    texto = contenido([{'texto': 'En combate.', 'fuente': 'F1', 'evidencia_literal': 'when: fight   phase.'}])
    assert VerificarRespuestaEstructurada(texto, fuentes(chunk()))[0] == 'respondido'


def test_varias_afirmaciones_citan_fuente_correspondiente():
    f = fuentes(chunk('a'), chunk('b', texto='A separate rule states: TARGET: Vehicles only.'))
    resp = contenido([
        {'texto': 'Se usa en combate.', 'fuente': 'F1', 'evidencia_literal': 'WHEN: Fight phase.'},
        {'texto': 'Otro efecto tiene objetivo distinto.', 'fuente': 'F2', 'evidencia_literal': 'TARGET: Vehicles only.'},
        {'texto': 'Se aplica durante combate.', 'fuente': 'F1', 'evidencia_literal': 'WHEN: Fight phase.'}])
    estado, salida, citas, _ = VerificarRespuestaEstructurada(resp, f)
    assert estado == 'respondido' and citas == ['F1', 'F2']
    assert salida.count('[F1]') == 2 and salida.count('[F2]') == 1


@pytest.mark.parametrize('cambio,motivo', [
    ({'fuente': 'F9'}, 'CitaDesconocida'),
    ({'evidencia_literal': 'No aparece en ningún documento.'}, 'ExtractoNoCoincideConFuente'),
    ({'evidencia_literal': 'corto'}, 'ExtractoInvalido'),
    ({'texto': 'Inventado [F9]'}, 'AfirmacionInvalida'),
    ({'texto': ''}, 'AfirmacionInvalida'),
    ({'texto': 'SIN_EVIDENCIA'}, 'AfirmacionInvalida'),
])
def test_condicion_invalida_es_bloqueada(cambio, motivo):
    a = {'texto': 'Se usa durante combate.', 'fuente': 'F1', 'evidencia_literal': 'WHEN: Fight phase.'}
    a.update(cambio)
    estado, respuesta, citas, causa = VerificarRespuestaEstructurada(contenido([a]), fuentes(chunk()))
    assert estado == 'invalido' and not respuesta and not citas and causa == motivo


@pytest.mark.parametrize('crudo,motivo', [
    ('{', 'JSONInvalido'),
    ('[]', 'EstructuraInvalida'),
    ('{}', 'EstructuraInvalida'),
    ('{"estado":"respondido", "afirmaciones":[], "extra":1}', 'EstructuraInvalida'),
    ('{"estado":"respondido", "afirmaciones":[]}', 'CantidadAfirmacionesInvalida'),
    ('{"estado":"quizas", "afirmaciones":[]}', 'EstructuraInvalida'),
    ('{"estado":"sin_evidencia", "afirmaciones":[{}]}', 'AbstencionConAfirmaciones'),
])
def test_formato_malformado_bloquea(crudo, motivo):
    assert VerificarRespuestaEstructurada(crudo, fuentes(chunk()))[3] == motivo


def test_abstencion_segura_y_sin_citas():
    assert VerificarRespuestaEstructurada(contenido([], 'sin_evidencia'), fuentes(chunk())) == (
        'sin_evidencia', '', [], 'AbstencionDelModelo')


def test_integracion_groq_json_unica_llamada_y_cita_validada():
    llamadas = []
    cliente = cliente_con(contenido(), llamadas)
    salida = ResponderPregunta('¿Cuándo se usa?', buscador=Buscador([chunk()]), cliente=cliente)
    assert salida['Estado'] == 'RespuestaConCitas'
    assert salida['EstrategiaCitas'] == 'JSONEstricto'
    assert salida['CitasUsadas'] == ['F1']
    assert salida['Respuesta'].endswith('[F1]')
    assert len(llamadas) == 1
    assert llamadas[0]['response_format']['json_schema']['strict'] is True
    assert llamadas[0]['include_reasoning'] is False
    assert llamadas[0]['messages'][0]['role'] == 'system'
    assert salida['Fuentes'][0]['pagina'] == 2


def test_integracion_no_exhibe_afirmacion_falsa():
    falso = contenido([{'texto': 'La regla permite todo.', 'fuente': 'F1',
                        'evidencia_literal': 'Esta regla no está aquí'}])
    salida = ResponderPregunta('¿Cuándo se usa?', buscador=Buscador([chunk()]),
                              cliente=cliente_con(falso, []))
    assert salida['Estado'] == 'RespuestaSinRespaldo'
    assert salida['Motivo'] == 'ExtractoNoCoincideConFuente'
    assert 'La regla permite todo.' not in salida['Respuesta']
    assert salida['CitasUsadas'] == []


def test_integracion_modelo_se_abstiene_no_inventa_citas():
    salida = ResponderPregunta('Pregunta sin datos', buscador=Buscador([chunk()]),
                              cliente=cliente_con(contenido([], 'sin_evidencia'), []))
    assert salida['Estado'] == 'SinEvidencia'
    assert salida['CitasUsadas'] == []
    assert salida['LlamoGroq'] is True


def test_modelo_no_soportado_no_admite_json_estricto():
    cliente = ClienteGroq(modelo='modelo/sin-json', transporte=lambda _: {})
    assert cliente.soporta_json_estricto is False
    with pytest.raises(ValueError, match='no soportado'):
        cliente.generar([{'role': 'system', 'content': 'a'},
                        {'role': 'user', 'content': 'b'}],
                       formato_respuesta=FormatoRespuestaEstructurada(fuentes(chunk())))


def test_groq_no_configura_formato_por_defecto():
    llamadas=[]
    cliente = cliente_con('Respuesta [F1]', llamadas)
    cliente.generar([{'role': 'system', 'content': 'a'},
                    {'role': 'user', 'content': 'b'}])
    assert 'response_format' not in llamadas[0]


def test_sin_evidencia_no_llama_a_groq_ni_inventa_respuesta():
    llamadas = []
    cliente = cliente_con(contenido(), llamadas)
    salida = ResponderPregunta('Cualquier cosa',
                              buscador=Buscador([chunk(requiere_revision=True)]), cliente=cliente)
    assert salida['Estado'] == 'SinEvidencia'
    assert not llamadas


def test_no_correcciones_silenciosas_si_fuente_distinta():
    f = fuentes(chunk('a'), chunk('b', texto='Una regla totalmente distinta.'))
    texto = contenido([{'texto': 'Dice cuando.', 'fuente': 'F2', 'evidencia_literal': 'WHEN: Fight phase.'}])
    assert VerificarRespuestaEstructurada(texto, f)[3] == 'ExtractoNoCoincideConFuente'


def test_estructura_no_permite_campo_extra_en_afirmacion():
    objeto = json.loads(contenido())
    objeto['afirmaciones'][0]['extra'] = 'inventado'
    assert VerificarRespuestaEstructurada(json.dumps(objeto), fuentes(chunk()))[3] == 'EstructuraAfirmacionInvalida'
