"""Auditoría offline de respuestas RAG para revisión humana.

Verifica referencias, documentos, páginas y extractos literales contra
VistaRecuperacionRAG.json. NO certifica que las afirmaciones sean ciertas.

Desde Backend/:
    python -m app.Generacion.AuditorRespuestasRAG --proyecto ..
    python -m app.Generacion.AuditorRespuestasRAG --proyecto .. --modo plantilla

No contacta a Groq ni a ChromaDB ni descarga modelos.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

from app.Procesamiento.EvaluadorRecuperacionRAG import ResolverBanco
from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
from app.Recuperacion.EvaluacionChromaRAG import GuardarReporte
from app.Recuperacion.IndiceChromaLocal import LeerVista

ESQUEMA_RESPUESTA = 'wh40k.respuesta.rag.v1'
ESQUEMA_AUDITORIA = 'wh40k.auditoria.respuestas.v1'
_CITA = re.compile(r'\[F[1-9][0-9]*\]')


def _texto_normalizado(t: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', t).casefold().split())


def _indice_vista(vista: dict) -> dict[str, dict]:
    if not isinstance(vista, dict) or vista.get('Esquema') != 'wh40k.vista.recuperacion.v1':
        raise ValueError('VistaRecuperacionRAG incompatible')
    chunks = vista.get('Chunks')
    if not isinstance(chunks, list) or not chunks:
        raise ValueError('Vista sin chunks')
    resultado = {}
    for c in chunks:
        if not isinstance(c, dict) or not isinstance(c.get('id'), str) or not c['id']:
            raise ValueError('Chunk sin identificador')
        if c['id'] in resultado:
            raise ValueError('Chunk duplicado')
        if not isinstance(c.get('metadata'), dict) or not isinstance(c.get('texto_original_limpio'), str):
            raise ValueError('Chunk incompleto')
        resultado[c['id']] = c
    return resultado


def _caso_referencia(pregunta: str, banco: dict | None, vista: dict) -> dict | None:
    """Solo acepta coincidencia exacta normalizada; no supone preguntas equivalentes."""
    if banco is None:
        return None
    if banco.get('Esquema') != 'wh40k.banco.recuperacion.v1':
        raise ValueError('Banco incompatible')
    coincidencias = [c for c in ResolverBanco(vista, banco)
                     if _texto_normalizado(c['pregunta_es']) == _texto_normalizado(pregunta)]
    if len(coincidencias) > 1:
        raise ValueError('Varias preguntas del banco coinciden')
    return coincidencias[0] if coincidencias else None


def AuditarRespuesta(reporte: dict, vista: dict, banco: dict | None = None) -> dict:
    """Control de trazabilidad, no juez automático de veracidad.

    Si falta evidencia_literal (informes anteriores), marca ausencia de datos;
    nunca afirma que un modelo respondió correctamente por el mero uso de [F1].
    """
    indice = _indice_vista(vista)
    if not isinstance(reporte, dict) or reporte.get('Esquema') != ESQUEMA_RESPUESTA:
        raise ValueError('RespuestaRAG.json no compatible')
    pregunta = reporte.get('Pregunta')
    estado = reporte.get('Estado')
    if not isinstance(pregunta, str) or not pregunta.strip() or estado not in (
        'RespuestaConCitas', 'RespuestaSinRespaldo', 'SinEvidencia', 'GeneracionIncompleta'):
        raise ValueError('Pregunta o estado de respuesta inválidos')
    fuentes = reporte.get('Fuentes')
    citas_usadas = reporte.get('CitasUsadas')
    respuesta = reporte.get('Respuesta')
    if not isinstance(fuentes, list) or not isinstance(citas_usadas, list) or not isinstance(respuesta, str):
        raise ValueError('Fuentes, citas o texto de respuesta inválidos')
    if len(fuentes) > 20 or len({f.get('cita') for f in fuentes if isinstance(f, dict)}) != len(fuentes):
        raise ValueError('Fuentes excedidas o etiquetas repetidas')
    por_cita = {}
    problemas = []
    detalles = []
    for i, f in enumerate(fuentes, 1):
        if not isinstance(f, dict) or f.get('cita') != f'F{i}':
            raise ValueError('Etiquetas de fuentes no consecutivas')
        c = indice.get(f.get('id'))
        metadatos = c['metadata'] if c else {}
        coincide = (c is not None and f.get('documento') == metadatos.get('documento')
                    and type(f.get('pagina')) is int and f['pagina'] == metadatos.get('pagina')
                    and f.get('ambito') == metadatos.get('ambito'))
        if not coincide:
            problemas.append('ProcedenciaInconsistente')
        if reporte.get('Ambito') == 'predeterminado' and c is not None and metadatos.get('seleccion_predeterminada') is not True:
            problemas.append('FuenteFueraDelAmbito')
        if c is not None and metadatos.get('requiere_revision') is True:
            problemas.append('FuentePendienteDeRevision')
        por_cita[f['cita']] = (f, c)
        detalles.append({'cita': f['cita'], 'id': f.get('id'), 'documento': f.get('documento'),
                         'pagina': f.get('pagina'), 'procedencia_valida': bool(coincide),
                         'riesgos': metadatos.get('riesgos_preindexacion', []) if c else []})
    referencias_en_texto = _CITA.findall(respuesta)
    usadas = list(dict.fromkeys(c[1:-1] for c in referencias_en_texto))
    if estado == 'RespuestaConCitas':
        if (not referencias_en_texto or list(dict.fromkeys(citas_usadas)) != usadas
                or any(c not in por_cita for c in usadas)
                or any(et not in referencias_en_texto for et in re.findall(r'\[F[^\]]*\]', respuesta))):
            problemas.append('CitasInconsistentes')
    elif citas_usadas or referencias_en_texto:
        problemas.append('CitasEnEstadoSinRespuesta')
    afirmaciones_guardadas = reporte.get('AfirmacionesConEvidencia')
    afirmaciones = []
    if estado == 'RespuestaConCitas':
        if afirmaciones_guardadas is None:
            problemas.append('ExtractosNoPersistidosEnReporteAntiguo')
        elif not isinstance(afirmaciones_guardadas, list) or not 1 <= len(afirmaciones_guardadas) <= 5:
            problemas.append('AfirmacionesIncompletas')
        else:
            partes_respuesta = respuesta.split('\n\n')
            if len(partes_respuesta) != len(afirmaciones_guardadas):
                problemas.append('AfirmacionesNoCoincidenConRespuesta')
            for i, a in enumerate(afirmaciones_guardadas):
                if not isinstance(a, dict) or set(a) != {'texto', 'cita', 'extracto_literal'}:
                    problemas.append('AfirmacionInvalida')
                    continue
                texto, cita, literal = a['texto'], a['cita'], a['extracto_literal']
                if not all(isinstance(x, str) and x.strip() for x in (texto, cita, literal)):
                    problemas.append('AfirmacionInvalida')
                    continue
                fuente, chunk = por_cita.get(cita, (None, None))
                literal_valido = bool(chunk and 8 <= len(literal.strip()) <= 300 and
                                      _texto_normalizado(literal) in _texto_normalizado(chunk['texto_original_limpio']))
                frase_guardada = f'{texto.strip()} [{cita}]'
                if i >= len(partes_respuesta) or partes_respuesta[i] != frase_guardada:
                    problemas.append('AfirmacionesNoCoincidenConRespuesta')
                if not literal_valido:
                    problemas.append('ExtractoNoCoincideConFuente')
                afirmaciones.append({
                    'numero': i+1, 'afirmacion': texto, 'cita': cita,
                    'extracto_literal': literal, 'extracto_comprobado_en_pdf_extraido': literal_valido,
                    'documento': fuente.get('documento') if fuente else None,
                    'pagina': fuente.get('pagina') if fuente else None,
                    'revision_humana': {
                        'es_correcta_segun_pdf': None,
                        'extracto_justifica_afirmacion': None,
                        'observaciones': ''
                    }
                })
    caso = _caso_referencia(pregunta, banco, vista)
    cobertura = None
    if caso is not None:
        grupos = [set(e['ids_aceptados']) for e in caso['_evidencias_resueltas']]
        ids_citados = {f['id'] for f in fuentes if isinstance(f, dict) and f['cita'] in usadas}
        completas = sum(bool(g & ids_citados) for g in grupos)
        cobertura = {
            'id_caso': caso['id'], 'respuesta_referencia': caso.get('respuesta_referencia', ''),
            'evidencias_esperadas': len(grupos), 'evidencias_citadas': completas,
            'todas_las_evidencias_citadas': completas == len(grupos),
            'advertencia': 'La coincidencia de ID no valida el contenido semántico de la respuesta.'
        }
    errores = list(dict.fromkeys(problemas))
    literal = (estado == 'RespuestaConCitas' and not errores and len(afirmaciones) > 0)
    return {
        'Esquema': ESQUEMA_AUDITORIA, 'Pregunta': pregunta, 'EstadoRespuesta': estado,
        'CoincideConPreguntaDelBanco': caso is not None,
        'ProcedenciaYCitasComprobadas': not errores if estado == 'RespuestaConCitas' else False,
        'ExtractosLiteralesComprobados': literal,
        'FidelidadSemanticaVerificada': False,
        'EstadoRevision': 'PendienteRevisionHumana',
        'Problemas': errores, 'Fuentes': detalles,
        'Afirmaciones': afirmaciones, 'ReferenciaBanco': cobertura,
        'Advertencias': [
            'Las coincidencias literales comprueban procedencia, no que una afirmación se deduzca del extracto.',
            'El texto se contrastó con la extracción de PDF; no con imágenes, diagramas ni vigencia actual.',
            'No se efectuaron llamadas a Groq ni a ChromaDB en esta auditoría.'
        ]
    }


def CrearPlantillaRevision(vista: dict, banco: dict) -> dict:
    """Crea 26 fichas de revisión sin generar respuestas ni llamadas externas."""
    casos = ResolverBanco(vista, banco)
    return {
        'Esquema': 'wh40k.plantilla.revision.humana.v1',
        'Casos': [{
            'id': c['id'], 'pregunta': c['pregunta_es'],
            'ambito': c['ambito_consulta'],
            'respuesta_referencia': c.get('respuesta_referencia', ''),
            'evidencias': [{
                'documento': e['documento'], 'pagina': e['pagina'],
                'ids_aceptados': e['ids_aceptados'], 'anclas': e['anclas']
            } for e in c['_evidencias_resueltas']],
            'revision_humana': {'respuesta_es_correcta': None,
                                'citas_sustentan_respuesta': None,
                                'observaciones': ''}
        } for c in casos],
        'TotalCasos': len(casos),
        'GroqLlamado': False,
        'Aviso': 'Esta es una plantilla de revisión, no una evaluación de respuestas generadas.'
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Auditoría offline de respuestas RAG con fuentes y páginas')
    parser.add_argument('--proyecto', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--vista', type=Path, default=None)
    parser.add_argument('--banco', type=Path, default=None)
    parser.add_argument('--respuesta', type=Path, default=None)
    parser.add_argument('--salida', type=Path, default=None)
    parser.add_argument('--modo', choices=('respuesta', 'plantilla'), default='respuesta')
    args = parser.parse_args()
    raiz = args.proyecto.expanduser().resolve()
    backend = raiz / 'Backend'
    vista_ruta = args.vista or backend / 'preprocesos' / 'VistaRecuperacionRAG.json'
    banco_ruta = args.banco or backend / 'evaluacion' / 'BancoPreguntasRAG.json'
    respuesta_ruta = args.respuesta or backend / 'preprocesos' / 'RespuestaRAG.json'
    salida = args.salida or (backend / ('preprocesos/PlantillaRevisionRAG.json' if args.modo == 'plantilla'
                                       else 'preprocesos/AuditoriaRespuestaRAG.json'))
    if salida.resolve() in {vista_ruta.resolve(), banco_ruta.resolve(), respuesta_ruta.resolve()}:
        parser.error('No sobrescribas archivos de origen')
    ComprobarPresupuesto(raiz, limite_bytes=LIMITE_BYTES_DEFECTO)
    vista = LeerVista(vista_ruta)
    banco = json.loads(banco_ruta.read_text(encoding='utf-8'))
    if args.modo == 'plantilla':
        reporte = CrearPlantillaRevision(vista, banco)
        print(f'Plantilla: {reporte["TotalCasos"]} casos; sin llamadas externas.')
    else:
        respuesta = json.loads(respuesta_ruta.read_text(encoding='utf-8'))
        reporte = AuditarRespuesta(respuesta, vista, banco)
        print(f'Estado: {reporte["EstadoRespuesta"]}; '
              f'extractos verificables: {reporte["ExtractosLiteralesComprobados"]}; '
              f'revisión humana: PENDIENTE; problemas: {reporte["Problemas"]}')
    GuardarReporte(reporte, salida, proyecto=raiz, limite_bytes=LIMITE_BYTES_DEFECTO)
    print(f'Salida: {salida}. Groq no fue llamado.')


if __name__ == '__main__':
    main()
