"""Pruebas independientes del preparador de preindexación para RAG.

No requieren PDF, ChromaDB, Groq, red ni modelos descargados.
"""
from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from app.Procesamiento.GeneradorChunksUniversales import GenerarChunksUniversales
from app.Procesamiento.PreparadorVistaRecuperacion import (
    PrepararVistaRecuperacion, GuardarVista, _limpiar_busqueda, _registros_puntos,
)


def corpus_paginas(*paginas: str, tipo='reglas_generales', nombre='reglas.pdf', version='1.0'):
    return {
        'Esquema': 'wh40k.documentos.v1',
        'Documentos': [{
            'Fuente': {
                'RutaRelativa': 'Pdfs/' + nombre,
                'Nombre': nombre,
                'SHA256': sha256((nombre + '|'.join(paginas)).encode()).hexdigest(),
                'TipoCandidato': tipo,
                'VersionDeclaradaCandidata': version,
                'VigenciaVerificada': False,
            },
            'Paginas': [
                {'PaginaPDF': i, 'TextoPDF': texto,
                 'Lectura': {'PosibleDobleColumna': False}}
                for i, texto in enumerate(paginas, 1)
            ],
        }],
    }


def preparar(*paginas, tipo='reglas_generales', nombre='reglas.pdf'):
    corpus = corpus_paginas(*paginas, tipo=tipo, nombre=nombre)
    chunks, _ = GenerarChunksUniversales(corpus)
    vista, auditoria = PrepararVistaRecuperacion(chunks, corpus)
    return corpus, chunks, vista, auditoria


def test_rechaza_esquema_chunks_invalido():
    c = corpus_paginas('Rules')
    with pytest.raises(ValueError, match='universales'):
        PrepararVistaRecuperacion({'Esquema': 'x', 'Chunks': []}, c)


def test_rechaza_esquema_corpus_invalido():
    c, ch, _, _ = preparar('Rules')
    c['Esquema'] = 'x'
    with pytest.raises(ValueError, match='documentos'):
        PrepararVistaRecuperacion(ch, c)


def test_rechaza_listas_faltantes():
    c, ch, _, _ = preparar('Rules')
    del ch['Chunks']
    with pytest.raises(ValueError, match='ausentes'):
        PrepararVistaRecuperacion(ch, c)


def test_no_modifica_los_json_originales():
    c, ch, _, _ = preparar('ALPHA\nSome rules.\nBETA\nAnother rule.\n')
    previo_c = copy.deepcopy(c)
    previo_ch = copy.deepcopy(ch)
    PrepararVistaRecuperacion(ch, c)
    assert c == previo_c and ch == previo_ch


def test_verifica_hash_y_procedencia():
    c, ch, vista, a = preparar('A rule of the battle.\n')
    assert a['Resumen']['ChunksOriginalesVerificados'] == len(ch['Chunks'])
    assert len(vista['Chunks']) > 0
    assert vista['Chunks'][0]['metadata']['sha256_documento'] == c['Documentos'][0]['Fuente']['SHA256']


def test_detecta_fuente_alterada():
    c, ch, _, _ = preparar('A rule of the battle.\n')
    c['Documentos'][0]['Paginas'][0]['TextoPDF'] = 'X rule of the battle.\n'
    with pytest.raises(ValueError, match='Hash'):
        PrepararVistaRecuperacion(ch, c)


def test_detecta_documento_alterado_en_metadatos():
    c, ch, _, _ = preparar('A rule of the battle.\n')
    ch['Chunks'][0]['metadata']['documento'] = 'otro.pdf'
    with pytest.raises(ValueError, match='documento'):
        PrepararVistaRecuperacion(ch, c)


def test_detecta_pagina_invalida():
    c, ch, _, _ = preparar('Rules of the battle.')
    ch['Chunks'][0]['control']['pagina_pdf'] = 5
    with pytest.raises(ValueError, match='Página'):
        PrepararVistaRecuperacion(ch, c)


def test_detecta_intervalo_malformado():
    c, ch, _, _ = preparar('Rules of the battle.')
    ch['Chunks'][0]['control']['inicio_texto_pdf'] = -1
    with pytest.raises(ValueError, match='Intervalo'):
        PrepararVistaRecuperacion(ch, c)


def test_prefijo_contextual_incluye_pagina_y_fuente():
    _, _, vista, _ = preparar('MOVEMENT\nA unit can move.\n')
    primero = vista['Chunks'][0]
    assert 'Página: 1' in primero['texto_embedding']
    assert 'Documento:' in primero['texto_embedding']
    assert 'A unit can move.' in primero['texto_embedding']


def test_encabezado_candidato_no_reescribe_texto_del_documento():
    c, _, vista, _ = preparar('MOVEMENT\nA unit can move.\n')
    assert vista['Chunks'][0]['texto_original_limpio'] == c['Documentos'][0]['Paginas'][0]['TextoPDF'].strip()


def test_limpia_caracteres_de_reemplazo_solo_en_vista():
    t = 'Warriors\n5 models\x08\ufffd\ufffd\ufffd85 pts'
    c, ch, vista, a = preparar(t, tipo='puntos')
    assert '\ufffd' not in vista['Chunks'][0]['texto_embedding']
    assert '\ufffd' in ch['Chunks'][0]['contenido']
    assert 'CaracteresReemplazoEnFuente' in vista['Chunks'][0]['metadata']['riesgos_preindexacion']
    assert a['Resumen']['Riesgos']['CaracteresReemplazoEnFuente'] == 1


def test_sin_fragmentos_indexables_no_lanza_error():
    _, ch, vista, auditoria = preparar('4\n')
    assert len(ch['Chunks']) == 1
    assert vista['Chunks'] == []
    assert auditoria['Resumen']['Riesgos']['no_indexable_en_origen'] == 1


def test_fuentes_historicas_no_se_seleccionan_predeterminadamente():
    _, _, vista, a = preparar('CODEX: FICTION\nWarriors\n5 models 100 pts', tipo='puntos')
    assert all(x['metadata']['seleccion_predeterminada'] is False for x in vista['Chunks'])
    assert a['Resumen']['ChunksSoloBajoConsultaExplicita'] == len(vista['Chunks'])


@pytest.mark.parametrize('tipo,esperado', [
    ('evento', False), ('campeonato', False), ('faccion', True),
    ('actualizacion', True), ('reglas_generales', True),
])
def test_ambito_y_seleccion_explicita(tipo, esperado):
    _, _, vista, _ = preparar('MECHANIC\nSome rules of the game.\n', tipo=tipo)
    assert vista['Chunks'][0]['metadata']['seleccion_predeterminada'] is esperado


def test_pregunta_y_respuesta_se_mantienen_juntas():
    _, _, vista, _ = preparar('Q: Can the unit shoot?\nA: Yes.\n')
    assert any('Q:' in v['texto_embedding'] and 'A:' in v['texto_embedding'] for v in vista['Chunks'])


def test_campo_estratagema_completo():
    _, _, vista, _ = preparar('BLADE OF JUSTICE\nWHEN: Fight phase.\nTARGET: Unit.\nEFFECT: More attacks.\n')
    assert any(all(s in v['texto_embedding'] for s in ('WHEN:', 'TARGET:', 'EFFECT:')) for v in vista['Chunks'])


def test_no_fusiona_dos_reglas_distintas():
    _, ch, vista, a = preparar('FIRST RULE\nA unit can attack.\nSECOND RULE\nA unit can move.\n')
    assert a['Resumen']['ChunksFusionadosPorContinuacion'] == 0
    assert len(vista['Chunks']) == len(ch['Chunks'])


def test_fusiona_unicamente_el_cierre_de_un_corchete():
    txt = 'CRITICAL HITS AND CRITICAL WOUNDS\nSomething [DEVASTATING\nWOUNDS] (24).\n'
    _, ch, vista, audit = preparar(txt)
    if len(ch['Chunks']) > 1:
        assert len(vista['Chunks']) <= len(ch['Chunks'])
    assert 'WOUNDS] (24).' in ''.join(x['texto_embedding'] for x in vista['Chunks'])


def test_identificadores_de_vista_reproducibles():
    c, ch, v, _ = preparar('FIRST RULE\nSome text.\nSECOND RULE\nOther text.\n')
    otro, _ = PrepararVistaRecuperacion(ch, c)
    assert [x['id'] for x in v['Chunks']] == [x['id'] for x in otro['Chunks']]
    assert len(set(x['id'] for x in v['Chunks'])) == len(v['Chunks'])


def test_reconoce_filas_puntos_multiples_modelos():
    _, _, vista, a = preparar('CODEX: A\nWarrior Squad\n5 models ����� 90 pts\n10 models (-10) 170 pts\n', tipo='puntos')
    filas = vista['RegistrosPuntosCandidatos']
    assert [(f['cantidad_modelos'], f['puntos_documentados']) for f in filas] == [(5, 90), (10, 170)]
    assert all(f['unidad_candidata'] == 'Warrior Squad' for f in filas)
    assert all(not f['vigencia_verificada'] for f in filas)
    assert a['Resumen']['RegistrosPuntosCandidatos'] == 2


def test_registro_puntos_mantiene_linea_original():
    linea = '5 models\x08���������(-5) 90 pts'
    _, _, vista, _ = preparar('INDEX: SOME ARMY\nWarrior\n' + linea, tipo='puntos')
    assert vista['RegistrosPuntosCandidatos'][0]['texto_linea_original'] == linea


def test_puntos_sin_faccion_no_inventan_contexto():
    _, _, vista, a = preparar('Unidentified Unit\n10 models 100 pts\n', tipo='puntos')
    assert vista['RegistrosPuntosCandidatos'] == []
    assert a['Resumen']['RegistrosPuntosSinContexto'] == 1


def test_mejoras_no_se_confunden_con_unidades():
    _, _, vista, a = preparar('CODEX: SOME ARMY\nDETACHMENT ENHANCEMENTS\nFancy Thing 15 pts\n', tipo='puntos')
    assert vista['RegistrosPuntosCandidatos'] == []


def test_puntos_contexto_dos_tablas_distintas():
    p1 = ('CODEX: IMPERIAL AGENTS\nARMY FACTION:\nAGENTS OF THE IMPERIUM\n'
          'Example Squad\n1 model 100 pts\nDETACHMENT ENHANCEMENTS\nSome Item 10 pts\n')
    p2 = ('EVERY MODEL HAS\nIMPERIUM KEYWORD\nExample Squad\n1 model 120 pts\n')
    _, _, vista, a = preparar(p1, p2, tipo='puntos')
    filas = vista['RegistrosPuntosCandidatos']
    assert len(filas) == 2
    assert 'ARMY FACTION' in filas[0]['contexto_tabla_candidato']
    assert 'EVERY MODEL HAS' in filas[1]['contexto_tabla_candidato']
    assert a['Resumen']['RegistrosPuntosSinContexto'] == 0


def test_guardado_controla_5gb_y_no_modifica_fuentes(tmp_path):
    _, _, vista, auditoria = preparar('BATTLE RULES\nSome rules.\n')
    salida = tmp_path / 'Backend' / 'preprocesos' / 'Vista.json'
    au = tmp_path / 'Backend' / 'preprocesos' / 'Audit.json'
    resultado = GuardarVista(vista, auditoria, salida=salida, salida_auditoria=au,
                            proyecto=tmp_path, limite_bytes=5_000_000_000)
    assert salida.exists() and au.exists()
    assert json.loads(salida.read_text())['Esquema'] == 'wh40k.vista.recuperacion.v1'
    assert resultado['TotalBytes'] > 0


def test_no_acepta_salida_fuera_del_proyecto(tmp_path):
    _, _, vista, auditoria = preparar('BATTLE RULES\nSome rules.\n')
    with pytest.raises(ValueError, match='dentro'):
        GuardarVista(vista, auditoria, salida=tmp_path.parent / 'fuera.json',
                    salida_auditoria=tmp_path / 'audit.json', proyecto=tmp_path)


def test_rechaza_presupuesto_insuficiente(tmp_path):
    _, _, vista, auditoria = preparar('BATTLE RULES\nSome rules.\n')
    with pytest.raises((ValueError, RuntimeError, OSError)):
        GuardarVista(vista, auditoria, salida=tmp_path / 'vista.json',
                    salida_auditoria=tmp_path / 'audit.json', proyecto=tmp_path,
                    limite_bytes=1)


def test_no_se_conecta_a_groq_chroma_ni_embeds():
    _, _, vista, a = preparar('Rules about a battle.')
    assert vista['Configuracion']['EmbeddingsGenerados'] is False
    assert a['Resumen']['UsaGroq'] is False
    assert a['Resumen']['UsaChromaDB'] is False
    assert a['Resumen']['PuedeIndexarYaConGarantiaSemantica'] is False
