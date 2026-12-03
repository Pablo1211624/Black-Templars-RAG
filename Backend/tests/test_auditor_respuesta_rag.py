"""Pruebas offline de trazabilidad de afirmaciones RAG; sin red ni modelos."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from app.Generacion.AuditorRespuestasRAG import (
    AuditarRespuesta, CrearPlantillaRevision, _indice_vista,
)
from app.Generacion.AsistenteRAG import ResponderPregunta
from app.Generacion.ClienteGroq import ClienteGroq, MODELO_GROQ_DEFECTO

PDF = 'Pdfs/black-templars.pdf'
TEXTO = ('SLAYERS OF ABOMINATIONS\nWHEN: Fight phase, when a friendly SWORD BRETHREN SQUAD '
         'unit is selected to fight.\nEFFECT: Your unit’s melee attacks targeting monsters have +2 S.')
PREGUNTA = '¿Cuándo utilizar Slayers of Abominations?'
LITERAL = 'WHEN: Fight phase, when a friendly SWORD BRETHREN SQUAD unit is selected to fight.'
AFIRMACION = 'Se usa durante la fase de combate cuando se selecciona un Sword Brethren Squad.'


def vista():
    return {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'id-real', 'texto_original_limpio': TEXTO, 'texto_embedding': TEXTO,
         'metadata': {'documento': PDF, 'pagina': 2, 'ambito': 'reglas_de_faccion',
                      'seleccion_predeterminada': True, 'requiere_revision': False,
                      'riesgos_preindexacion': []}}
    ]}


def banco():
    return {'Esquema': 'wh40k.banco.recuperacion.v1', 'Casos': [
        {'id': 'BT_01', 'pregunta_es': PREGUNTA,
         'consulta_en': 'When can Slayers of Abominations be used?',
         'ambito_consulta': 'predeterminado',
         'respuesta_referencia': 'Cuando se elija una unidad Sword Brethren para combatir.',
         'evidencias': [{'documento': PDF, 'pagina': 2,
                        'anclas': ['SLAYERS OF ABOMINATIONS', 'WHEN: Fight phase']}]}]}


def respuesta(*, pregunta=PREGUNTA, texto=AFIRMACION, literal=LITERAL):
    return {'Esquema': 'wh40k.respuesta.rag.v1', 'Pregunta': pregunta,
            'Ambito': 'predeterminado', 'Estado': 'RespuestaConCitas',
            'Respuesta': f'{texto} [F1]', 'CitasUsadas': ['F1'],
            'Fuentes': [{'cita': 'F1', 'id': 'id-real', 'documento': PDF,
                         'pagina': 2, 'ambito': 'reglas_de_faccion'}],
            'AfirmacionesConEvidencia': [
                {'texto': texto, 'cita': 'F1', 'extracto_literal': literal}]}


def test_respuesta_correctamente_citada_pasa_controles_documentales():
    r = AuditarRespuesta(respuesta(), vista(), banco())
    assert r['ProcedenciaYCitasComprobadas'] is True
    assert r['ExtractosLiteralesComprobados'] is True
    assert r['CoincideConPreguntaDelBanco'] is True
    assert r['ReferenciaBanco']['todas_las_evidencias_citadas'] is True
    assert r['FidelidadSemanticaVerificada'] is False
    assert r['Afirmaciones'][0]['revision_humana']['extracto_justifica_afirmacion'] is None


def test_afirmacion_falsa_con_cita_literaria_no_se_declara_verdadera():
    r = AuditarRespuesta(respuesta(texto='Esta estratagema se puede activar veinte veces.'), vista(), banco())
    assert r['ExtractosLiteralesComprobados'] is True
    assert r['FidelidadSemanticaVerificada'] is False
    assert r['EstadoRevision'] == 'PendienteRevisionHumana'


def test_fuente_modificada_en_la_pagina_detectada():
    r = respuesta(); r['Fuentes'][0]['pagina'] = 3
    salida = AuditarRespuesta(r, vista())
    assert 'ProcedenciaInconsistente' in salida['Problemas']
    assert not salida['ExtractosLiteralesComprobados']


def test_documento_modificado_detectado():
    r = respuesta(); r['Fuentes'][0]['documento'] = 'Pdfs/otro.pdf'
    assert 'ProcedenciaInconsistente' in AuditarRespuesta(r, vista())['Problemas']


def test_ambito_modificado_detectado():
    r = respuesta(); r['Fuentes'][0]['ambito'] = 'campeonato_especifico'
    assert 'ProcedenciaInconsistente' in AuditarRespuesta(r, vista())['Problemas']


def test_fuente_no_permitida_en_consulta_predeterminada():
    v = vista(); v['Chunks'][0]['metadata']['seleccion_predeterminada'] = False
    assert 'FuenteFueraDelAmbito' in AuditarRespuesta(respuesta(), v)['Problemas']


def test_fuente_pendiente_de_revision_reportada():
    v = vista(); v['Chunks'][0]['metadata']['requiere_revision'] = True
    assert 'FuentePendienteDeRevision' in AuditarRespuesta(respuesta(), v)['Problemas']


def test_extracto_alterado_detectado():
    r = AuditarRespuesta(respuesta(literal='Extracto inventado que no está en ninguna parte'), vista())
    assert 'ExtractoNoCoincideConFuente' in r['Problemas']
    assert r['Afirmaciones'][0]['extracto_comprobado_en_pdf_extraido'] is False


def test_extracto_admite_mayusculas_y_espaciado():
    r = AuditarRespuesta(respuesta(literal='when:  FIGHT phase, WHEN a friendly  sword brethren squad unit is selected to fight.'), vista())
    assert r['ExtractosLiteralesComprobados'] is True


def test_reporte_anterior_no_persistia_extractos_y_no_se_aprueba():
    r = respuesta(); del r['AfirmacionesConEvidencia']
    resultado = AuditarRespuesta(r, vista())
    assert 'ExtractosNoPersistidosEnReporteAntiguo' in resultado['Problemas']
    assert not resultado['ExtractosLiteralesComprobados']


def test_afirmacion_desacoplada_de_texto_visible_detectada():
    r = respuesta(); r['AfirmacionesConEvidencia'][0]['texto'] = 'Una oración distinta'
    assert 'AfirmacionesNoCoincidenConRespuesta' in AuditarRespuesta(r, vista())['Problemas']


def test_cita_no_coincide_con_citas_usadas():
    r = respuesta(); r['CitasUsadas'] = []
    assert 'CitasInconsistentes' in AuditarRespuesta(r, vista())['Problemas']


def test_cita_falsa_presente_en_el_texto_no_pasa():
    r = respuesta(); r['Respuesta'] += ' [F9]'
    assert 'CitasInconsistentes' in AuditarRespuesta(r, vista())['Problemas']


def test_estado_sin_evidencia_no_inventa_aprobacion():
    r = respuesta(); r.update({'Estado': 'SinEvidencia', 'Respuesta': 'No hay evidencia.',
                               'Fuentes': [], 'CitasUsadas': []})
    r.pop('AfirmacionesConEvidencia')
    salida = AuditarRespuesta(r, vista())
    assert salida['EstadoRevision'] == 'PendienteRevisionHumana'
    assert not salida['ExtractosLiteralesComprobados']


def test_pregunta_no_identica_a_banco_no_se_supone_equivalente():
    r = respuesta(pregunta='¿Qué bonificación otorga Slayers of Abominations?')
    salida = AuditarRespuesta(r, vista(), banco())
    assert salida['CoincideConPreguntaDelBanco'] is False
    assert salida['ReferenciaBanco'] is None


def test_auditor_no_muta_origenes():
    r, v, b = respuesta(), vista(), banco()
    original = deepcopy((r, v, b))
    AuditarRespuesta(r, v, b)
    assert (r, v, b) == original


@pytest.mark.parametrize('cambio', [
    {'Esquema': 'invalido'}, {'Pregunta': ''}, {'Estado': 'OK'},
    {'Fuentes': 'no-lista'}, {'CitasUsadas': None}, {'Respuesta': None},
])
def test_rechaza_reporte_malformado(cambio):
    r = respuesta(); r.update(cambio)
    with pytest.raises(ValueError):
        AuditarRespuesta(r, vista())


def test_indice_rechaza_ids_duplicados():
    v = vista(); v['Chunks'].append(deepcopy(v['Chunks'][0]))
    with pytest.raises(ValueError, match='duplicado'):
        _indice_vista(v)


def test_plantilla_no_genera_ninguna_respuesta():
    p = CrearPlantillaRevision(vista(), banco())
    assert p['GroqLlamado'] is False and p['TotalCasos'] == 1
    assert p['Casos'][0]['respuesta_referencia']
    assert p['Casos'][0]['revision_humana']['respuesta_es_correcta'] is None


def test_banco_roto_detectado_no_inventa_pagina():
    b = banco(); b['Casos'][0]['evidencias'][0]['pagina'] = 99
    with pytest.raises(ValueError):
        CrearPlantillaRevision(vista(), b)


def test_integracion_con_modulo_generador_guarda_extracto_y_no_cambia_respuesta():
    class Buscador:
        def buscar(self, *_args, **_kwargs):
            return [{'id': 'id-real', 'texto': TEXTO,
                     'metadata': {'documento': PDF, 'pagina': 2, 'ambito': 'reglas_de_faccion',
                                  'seleccion_predeterminada': True, 'requiere_revision': False,
                                  'riesgos_preindexacion': []}}]
    bruto = json.dumps({'estado': 'respondido', 'afirmaciones': [
        {'texto': AFIRMACION, 'fuente': 'F1', 'evidencia_literal': LITERAL}
    ]}, ensure_ascii=False)
    def transporte(payload):
        assert 'response_format' in payload
        return {'model': MODELO_GROQ_DEFECTO,
                'choices': [{'message': {'content': bruto}, 'finish_reason': 'stop'}],
                'usage': {'total_tokens': 90}}
    groq = ClienteGroq(api_key='sin-credencial-real', transporte=transporte)
    r = ResponderPregunta(PREGUNTA, buscador=Buscador(), cliente=groq)
    assert r['Estado'] == 'RespuestaConCitas'
    assert r['Respuesta'] == f'{AFIRMACION} [F1]'
    assert r['AfirmacionesConEvidencia'] == [
        {'texto': AFIRMACION, 'cita': 'F1', 'extracto_literal': LITERAL}]
    aud = AuditarRespuesta(r, vista(), banco())
    assert aud['ExtractosLiteralesComprobados'] is True


def test_plantilla_corpus_real_y_banco_activo_si_estan_disponibles():
    raiz = Path(__file__).resolve().parents[1]
    corpus = raiz / 'preprocesos' / 'VistaRecuperacionRAG.json'
    banco_ruta = raiz / 'evaluacion' / 'BancoPreguntasRAG.json'
    if not corpus.exists() or not banco_ruta.exists():
        pytest.skip('El corpus real no fue copiado a este entorno')
    banco=json.loads(banco_ruta.read_text(encoding='utf-8'))
    p = CrearPlantillaRevision(json.loads(corpus.read_text()), banco)
    assert p['TotalCasos'] == len(banco['Casos'])
    assert len({e['documento'] for c in p['Casos'] for e in c['evidencias']}) >= 2
