"""Pruebas del chunking universal. No requieren PDF, Groq, Chroma ni red."""
from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path
import pytest

from app.Procesamiento.GeneradorChunksUniversales import (
    GenerarChunksUniversales, GuardarChunksUniversales,
    _limpio, _lineas, _titulo_fuerte, _anclas, _particionar, _tipo_fragmento,
)


def corpus_de_paginas(*paginas, tipo='general_no_clasificado', ruta='prueba.pdf', version=None, sha='sha-prueba'):
    return {
        'Esquema': 'wh40k.documentos.v1',
        'Documentos': [{
            'Fuente': {
                'RutaRelativa': ruta, 'Nombre': ruta.split('/')[-1], 'SHA256': sha,
                'TipoCandidato': tipo, 'VersionDeclaradaCandidata': version,
                'VigenciaVerificada': False,
            },
            'Paginas': [
                {'PaginaPDF': n + 1, 'TextoPDF': s,
                 'ImagenesReferenciadas': 1,
                 'Lectura': {'PosibleDobleColumna': False}}
                for n, s in enumerate(paginas)
            ],
        }],
    }


def hacer(texto, tipo='general_no_clasificado', **k):
    return GenerarChunksUniversales(corpus_de_paginas(texto, tipo=tipo, **k))


def test_requiere_esquema_documental_correcto():
    with pytest.raises(ValueError, match='wh40k'):
        GenerarChunksUniversales({'Esquema': 'otro', 'Documentos': []})


def test_rechaza_corpus_sin_documentos():
    with pytest.raises(ValueError, match='documento'):
        GenerarChunksUniversales({'Esquema': 'wh40k.documentos.v1', 'Documentos': []})


@pytest.mark.parametrize('tamano', [0, 299, 20001, 700.0, True])
def test_limite_chunk_invalido(tamano):
    with pytest.raises(ValueError, match='max_caracteres'):
        GenerarChunksUniversales(corpus_de_paginas('Texto útil'), max_caracteres=tamano)


def test_rechaza_documento_incompleto():
    with pytest.raises(ValueError, match='mal formado'):
        GenerarChunksUniversales({'Esquema': 'wh40k.documentos.v1', 'Documentos': [{}]})


def test_no_modifica_json_de_entrada():
    c = corpus_de_paginas('REGLAS\nTexto original.\n')
    previo = copy.deepcopy(c)
    GenerarChunksUniversales(c)
    assert c == previo


def test_reconstruye_con_exactitud_caracteres_de_origen():
    texto = 'RULES\n\x07When charged, roll one D6.\nNEXT SECTION\nDetails.\n\n'
    resultado, audit = hacer(texto)
    cortes = [x['control'] for x in resultado['Chunks']]
    assert ''.join(texto[x['inicio_texto_pdf']:x['fin_texto_pdf']] for x in cortes) == texto
    assert audit['Resumen']['CoberturaExacta']
    assert audit['Resumen']['CaracteresFuenteRecorridos'] == len(texto)


def test_sha256_fragmento_se_verifica_con_fuente_original():
    texto = 'MOVEMENT\nA unit can advance.\n'
    resultado, _ = hacer(texto)
    for chunk in resultado['Chunks']:
        ctrl = chunk['control']
        trozo = texto[ctrl['inicio_texto_pdf']:ctrl['fin_texto_pdf']]
        assert sha256(trozo.encode()).hexdigest() == ctrl['sha256_fragmento_original']


def test_limpieza_no_afecta_fuente_y_quita_controles():
    texto = 'RULE\n\x07Text\x16 begins.\n'
    resultado, _ = hacer(texto)
    assert '\x07' not in ''.join(c['contenido'] for c in resultado['Chunks'])
    assert resultado['Chunks'][0]['control']['caracteres_originales'] > 0
    assert texto.endswith('begins.\n')


def test_pregunta_respuesta_juntas_incluyendo_lineas_multilinea():
    texto = 'FAQ\nQ: Can my model attack after\n moving this turn?\nA: Yes, but only if allowed.\n'
    resultado, _ = hacer(texto)
    qs = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'pregunta_respuesta']
    assert len(qs) == 1
    assert 'Q: Can my model attack' in qs[0]['contenido']
    assert 'A: Yes' in qs[0]['contenido']


def test_preguntas_distintas_no_se_fusionan():
    texto = 'FAQ\nQ: First question?\nA: First answer.\nQ: Second question?\nA: Second answer.\n'
    resultado, _ = hacer(texto)
    q = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'pregunta_respuesta']
    assert len(q) == 2
    assert 'Second' not in q[0]['contenido']
    assert 'First' not in q[1]['contenido']


def test_referencia_de_regla_junto_a_pregunta():
    texto = 'CORE RULES\n01.02.03\nQ: Does this apply?\nA: Yes.\n'
    resultado, _ = hacer(texto, tipo='campeonato')
    qs = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'pregunta_respuesta']
    assert len(qs) == 1
    assert '01.02.03\nQ: Does this apply?' in qs[0]['contenido']


def test_respuesta_con_punto_es_reconocida():
    texto = 'FAQ\nQ: Is it possible?\nA. Yes.\n'
    resultado, _ = hacer(texto)
    assert any(c['metadata']['tipo_chunk'] == 'pregunta_respuesta' for c in resultado['Chunks'])


def test_pregunta_sin_respuesta_no_se_inventa():
    resultado, audit = hacer('FAQ\nQ: Can I do this?\n')
    assert any(c['metadata']['tipo_chunk'] == 'pregunta_sin_respuesta' for c in resultado['Chunks'])
    assert audit['Resumen']['Advertencias']['pregunta_sin_respuesta'] == 1


def test_pregunta_no_se_corta_en_titulo_mayusculas():
    texto = 'FAQ\nQ: Is the keyword\nMONSTER\nvalid?\nA: Yes, if mentioned.\n'
    resultado, _ = hacer(texto)
    q = next(c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'pregunta_respuesta')
    assert 'MONSTER\nvalid?' in q['contenido']


def test_cada_estratagema_conserva_when_target_effect():
    texto = ('BLADE OF JUSTICE\n1CP\nDETACHMENT STRATAGEM\nNarrative.\n'
             'WHEN: Fight phase.\nTARGET: One unit.\nEFFECT: Add strength.\n'
             'SECOND BLADE\n1CP\nDETACHMENT STRATAGEM\n'
             'WHEN: Charge phase.\nTARGET: Other unit.\nEFFECT: Advance.\n')
    resultado, _ = hacer(texto, tipo='faccion')
    estrat = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'estratagema']
    assert len(estrat) == 2
    assert estrat[0]['contenido'].startswith('BLADE OF JUSTICE')
    assert 'SECOND BLADE' not in estrat[0]['contenido']
    assert 'TARGET:' in estrat[1]['contenido'] and 'EFFECT:' in estrat[1]['contenido']


def test_estratagema_larga_no_se_rompe_en_tres_campos():
    texto = 'WAR CRY\nWHEN: Fight phase.\nTARGET: Unit.\nEFFECT: ' + ('No unit can advance. ' * 60)
    resultado, _ = GenerarChunksUniversales(corpus_de_paginas(texto, tipo='faccion'), max_caracteres=300)
    estrat = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'estratagema']
    assert len(estrat) == 1
    assert estrat[0]['metadata']['requiere_revision']


def test_texto_largo_se_divide_en_lineas_sin_perdidas():
    texto = '\n'.join('This rule has a condition and outcome.' * 4 for i in range(10))
    resultado, audit = GenerarChunksUniversales(corpus_de_paginas(texto), max_caracteres=300)
    assert len(resultado['Chunks']) >= 3
    assert audit['Resumen']['CoberturaExacta']
    assert all(len(c['contenido']) <= 300 for c in resultado['Chunks'])


def test_linea_sin_saltos_mas_larga_conservada_y_marcada():
    resultado, audit = GenerarChunksUniversales(corpus_de_paginas('x' * 700), max_caracteres=300)
    assert len(resultado['Chunks']) == 1
    assert resultado['Chunks'][0]['metadata']['requiere_revision']
    assert audit['Resumen']['Advertencias']['chunk_extenso'] == 1


def test_tabla_de_puntos_no_simplifica_ni_calcula_valores():
    texto = 'CODEX: FICTIONAL\nWarrior Unit\n5 models 90 pts\n10 models 180 pts\n'
    resultado, audit = hacer(texto, tipo='puntos', version='2.3')
    puntos = [c for c in resultado['Chunks'] if c['metadata']['tipo_chunk'] == 'tabla_puntos_candidata']
    assert puntos and '10 models 180 pts' in puntos[0]['contenido']
    assert puntos[0]['metadata']['requiere_revision']
    assert puntos[0]['metadata']['version_candidata'] == '2.3'
    assert audit['Resumen']['Advertencias']['tabla_no_reconstruida'] > 0


def test_actualizacion_conserva_frase_original():
    txt = 'ARMY RULES\nChange to:\nThe unit gains an ability.\n'
    resultado, _ = hacer(txt, tipo='actualizacion')
    assert any(c['metadata']['tipo_chunk'] == 'actualizacion_regla' for c in resultado['Chunks'])
    assert 'Change to:' in ''.join(c['contenido'] for c in resultado['Chunks'])


def test_pagina_sin_texto_registrada_sin_ocr():
    resultado, audit = GenerarChunksUniversales(corpus_de_paginas('Some rules', '', 'Other rules'))
    assert audit['Resumen']['PaginasSinTextoUtil'] == 1
    assert audit['PaginasRequierenRevisionVisual'][0]['PaginaPDF'] == 2
    assert all(c['metadata']['pagina'] != 2 for c in resultado['Chunks'])


def test_pagina_que_solo_es_un_folio_no_se_indexa():
    resultado, _ = hacer('35\n')
    assert len(resultado['Chunks']) == 1
    assert resultado['Chunks'][0]['metadata']['indexable'] is False


def test_doble_columna_se_marca_sin_asegurar_orden():
    c = corpus_de_paginas('First rule\nSecond rule\n')
    c['Documentos'][0]['Paginas'][0]['Lectura']['PosibleDobleColumna'] = True
    r, a = GenerarChunksUniversales(c)
    assert all(ch['metadata']['orden_columnas_no_verificado'] for ch in r['Chunks'])
    assert a['Resumen']['Advertencias']['orden_columnas_no_verificado'] > 0


def test_ambito_de_campeonato_no_es_regla_general():
    resultado, _ = hacer('SPECIFIC RULING\nApplies to the event.\n', tipo='campeonato')
    meta = resultado['Chunks'][0]['metadata']
    assert meta['ambito'] == 'campeonato_especifico'
    assert meta['vigencia_verificada'] is False


def test_munitorum_no_afirma_vigencia():
    resultado, _ = hacer('CODEX: ARMY\nWarrior 1 model 50 pts\n', tipo='puntos')
    assert resultado['Chunks'][0]['metadata']['ambito'] == 'historico_o_vigencia_no_verificada'


def test_nuevos_documentos_con_tipo_desconocido_se_procesan():
    resultado, audit = hacer('SOME EXTERNAL HANDBOOK\nNew rule text.')
    assert audit['Resumen']['Documentos'] == 1
    assert resultado['Chunks']


def test_ids_reproducibles_y_original_no_mutado():
    corpus = corpus_de_paginas('ONE\nNew rule with outcome.\n')
    r1, _ = GenerarChunksUniversales(corpus)
    r2, _ = GenerarChunksUniversales(corpus)
    assert [x['id'] for x in r1['Chunks']] == [x['id'] for x in r2['Chunks']]


def test_diferente_sha_o_ruta_diferentes_ids():
    x, _ = hacer('Rule text', ruta='first.pdf', sha='sha1')
    y, _ = hacer('Rule text', ruta='first.pdf', sha='sha2')
    z, _ = hacer('Rule text', ruta='other.pdf', sha='sha1')
    assert len({x['Chunks'][0]['id'], y['Chunks'][0]['id'], z['Chunks'][0]['id']}) == 3


def test_multiples_pdf_y_paginas_sin_nombres_predefinidos():
    c = corpus_de_paginas('Rule A', 'Rule B', ruta='folder/a.pdf')
    c['Documentos'].append(corpus_de_paginas('Rule C', tipo='evento', ruta='other/b.pdf', sha='another')['Documentos'][0])
    r, a = GenerarChunksUniversales(c)
    assert len(a['Documentos']) == 2
    assert a['Resumen']['Documentos'] == 2
    assert a['Resumen']['Paginas'] == 3
    assert a['Resumen']['CoberturaExacta']


def test_metadatos_valores_compatibles_con_chroma():
    resultado, _ = hacer('RULE\nText explaining the answer.\n')
    for c in resultado['Chunks']:
        assert all(isinstance(v, (str, int, float, bool)) for v in c['metadata'].values())


def test_guardado_local_sin_necesidad_de_red(tmp_path):
    resultado, auditoria = hacer('RULE\nText.\n')
    salida = tmp_path / 'preprocesos' / 'chunks.json'
    audit = tmp_path / 'preprocesos' / 'audit.json'
    medicion = GuardarChunksUniversales(resultado, auditoria, salida=salida,
                                        salida_auditoria=audit, raiz=tmp_path)
    assert json.loads(salida.read_text())['Esquema'] == 'wh40k.chunks.universales.v1'
    assert json.loads(audit.read_text())['Resumen']['CoberturaExacta']
    assert medicion['DentroDelLimite']


def test_guardado_no_puede_salir_del_proyecto(tmp_path):
    r, a = hacer('Rule')
    with pytest.raises(ValueError, match='dentro'):
        GuardarChunksUniversales(r, a, salida=tmp_path / 'c.json',
                                salida_auditoria=tmp_path.parent / 'outside.json', raiz=tmp_path)


def test_guardado_dos_destinos_iguales_rechazados(tmp_path):
    r, a = hacer('Rule')
    with pytest.raises(ValueError, match='diferentes'):
        GuardarChunksUniversales(r, a, salida=tmp_path / 'c.json',
                                salida_auditoria=tmp_path / 'c.json', raiz=tmp_path)


def test_guardado_rechaza_exceder_presupuesto_sin_crear_archivos(tmp_path):
    r, a = hacer('This is a long rule which contains more text.' * 100)
    s = tmp_path / 'chunks.json'
    d = tmp_path / 'audit.json'
    with pytest.raises(RuntimeError, match='excedido'):
        GuardarChunksUniversales(r, a, salida=s, salida_auditoria=d,
                                raiz=tmp_path, limite_bytes=100)
    assert not s.exists() and not d.exists()


def test_no_se_vuelve_a_leer_pdf_ni_se_llama_groq():
    r, a = hacer('A rule from a preprocessed corpus')
    assert r['Origen'] == 'wh40k.documentos.v1'
    assert not a['Resumen']['UsaGroq']
    assert not a['Resumen']['UsaEmbeddings']
    assert not a['Resumen']['UsaChromaDB']


def test_no_se_confunde_bold_de_cuerpo_con_titulo():
    assert not _titulo_fuerte('When the unit attacks, you can re-roll one hit roll.')
    assert not _titulo_fuerte('WHEN: Fight phase.')
    assert _titulo_fuerte('MARSHAL’S HOUSEHOLD')


def test_fragmento_intermedio_hereda_titulo_de_pagina():
    contenido = 'ARMY RULES\n' + ('A valid rule sentence explaining the effect.\n' * 35)
    resultado, audit = GenerarChunksUniversales(corpus_de_paginas(contenido), max_caracteres=300)
    assert len(resultado['Chunks']) > 3
    assert all(c['metadata']['seccion_candidata'] == 'ARMY RULES' for c in resultado['Chunks'])
    assert audit['Resumen']['CoberturaExacta']
