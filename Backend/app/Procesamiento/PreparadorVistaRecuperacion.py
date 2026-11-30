"""Vista conservadora para la futura recuperación del RAG Warhammer 40K.

No ejecuta embeddings, Groq, ChromaDB, simulaciones ni comprueba reglas vigentes.
Verifica la procedencia exacta de cada chunk contra DocumentosProcesados.json;
crea texto contextual de búsqueda y registros *candidatos* de puntos históricos.
Los JSON originales permanecen intactos.

Desde Backend/:
  python -m app.Procesamiento.PreparadorVistaRecuperacion --proyecto ..
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

try:
    from .AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
except ImportError:
    from AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO

BACKEND = Path(__file__).resolve().parents[2]
CHUNKS = BACKEND / 'preprocesos' / 'ChunksUniversales.json'
CORPUS = BACKEND / 'preprocesos' / 'DocumentosProcesados.json'
SALIDA = BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json'
AUDITORIA = BACKEND / 'preprocesos' / 'AuditoriaPreindexacionRAG.json'

_PUNTOS_FILA = re.compile(r'^\s*(\d{1,3})\s+models?\b.*?\b(\d{1,5})\s*pts\s*$', re.I)
_CABECERA = re.compile(r'^(?:CODEX|INDEX|CODEX SUPPLEMENT)\s*:', re.I)
_FOLIO = re.compile(r'^\s*\d{1,3}\s*$')
_NO_UNIDAD = re.compile(r'^(?:DETACHMENT ENHANCEMENTS|FORGE WORLD POINTS VALUES|UNITS|ARMY FACTION|CODEX:|INDEX:)', re.I)


def _limpiar_busqueda(texto: str) -> str:
    """Limpia solo la vista de búsqueda; la fuente original no se toca."""
    texto = re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', ' ', texto)
    texto = re.sub(r'\ufffd{2,}', ' ', texto)
    texto = re.sub(r'(?m)[ \t]{2,}', ' ', texto)
    return texto.strip()


def _origen_verificado(registro: dict, corpus: dict) -> str:
    control, meta = registro['control'], registro['metadata']
    fuente = corpus['Documentos'][control['indice_documento']]
    info = fuente['Fuente']
    if (info['RutaRelativa'] != meta['documento'] or
            info['SHA256'] != meta['sha256_documento']):
        raise ValueError('Chunk con documento o hash de documento incompatible')
    paginas = {p['PaginaPDF']: p for p in fuente['Paginas']}
    if control['pagina_pdf'] not in paginas or meta['pagina'] != control['pagina_pdf']:
        raise ValueError('Página de chunk no encontrada o no coincide')
    texto = paginas[control['pagina_pdf']]['TextoPDF']
    inicio, fin = control['inicio_texto_pdf'], control['fin_texto_pdf']
    if (not isinstance(inicio, int) or not isinstance(fin, int) or
            inicio < 0 or fin <= inicio or fin > len(texto)):
        raise ValueError('Intervalo de chunk inválido')
    origen = texto[inicio:fin]
    if sha256(origen.encode('utf-8')).hexdigest() != control['sha256_fragmento_original']:
        raise ValueError('Hash de contenido original no coincide')
    return origen


def _unir_continuacion(anterior: dict, siguiente: dict) -> bool:
    """Fusionar únicamente palabras partidas muy evidentes, nunca reglas distintas."""
    a, b = anterior, siguiente
    ca, cb = a['control'], b['control']
    if (a['metadata']['documento'] != b['metadata']['documento'] or
            a['metadata']['pagina'] != b['metadata']['pagina'] or
            ca['fin_texto_pdf'] != cb['inicio_texto_pdf'] or
            a['metadata']['tipo_chunk'] != 'texto_general' or
            b['metadata']['tipo_chunk'] != 'texto_general'):
        return False
    ta, tb = a['contenido'].rstrip(), b['contenido'].lstrip()
    if not ta or not tb or len(ta) > 500 or len(tb) > 150:
        return False
    return (ta.count('[') > ta.count(']') and ']' in tb[:100])


def _registros_puntos(documentos: list[dict]) -> tuple[list[dict], list[dict]]:
    """Extrae SOLO candidatos literal-number desde Munitorum; no valida tarifas."""
    filas = []
    problemas = []
    for documento in documentos:
        info = documento['Fuente']
        if info.get('TipoCandidato') != 'puntos':
            continue
        faccion = ''
        unidad = ''
        en_mejoras = False
        contexto_tabla = ''
        ruta = info['RutaRelativa']
        for pagina in documento['Paginas']:
            lineas = pagina['TextoPDF'].splitlines()
            for i, linea in enumerate(lineas):
                s = _limpiar_busqueda(linea).strip()
                if not s:
                    continue
                if _CABECERA.match(s):
                    faccion = s
                    unidad = ''
                    en_mejoras = False
                    continue
                if re.match(r'^ARMY FACTION\s*:', s, re.I):
                    contexto_tabla = s
                    if i + 1 < len(lineas) and s.endswith(':'):
                        contexto_tabla += ' ' + _limpiar_busqueda(lineas[i + 1])
                    en_mejoras = False
                    unidad = ''
                    continue
                if s.upper().startswith('EVERY MODEL HAS'):
                    contexto_tabla = s
                    if i + 1 < len(lineas):
                        contexto_tabla += ' ' + _limpiar_busqueda(lineas[i + 1])
                    en_mejoras = False
                    unidad = ''
                    continue
                if re.match(r'^DETACHMENT ENHANCEMENTS\b', s, re.I):
                    en_mejoras = True
                    unidad = ''
                    continue
                fila = _PUNTOS_FILA.match(s)
                if fila:
                    if en_mejoras or not faccion or not unidad:
                        problemas.append({'Documento': ruta, 'PaginaPDF': pagina['PaginaPDF'],
                                          'Linea': i + 1, 'Motivo': 'FilaSinContextoSeguro',
                                          'Texto': s[:200]})
                        continue
                    cantidad, puntos = int(fila.group(1)), int(fila.group(2))
                    ident = sha256(f'{info["SHA256"]}|{pagina["PaginaPDF"]}|{i}|{linea}'.encode()).hexdigest()[:24]
                    filas.append({
                        'id': 'wh40k_p_' + ident,
                        'documento': ruta,
                        'pagina': pagina['PaginaPDF'],
                        'faccion_candidata': faccion,
                        'unidad_candidata': unidad,
                        'contexto_tabla_candidato': contexto_tabla,
                        'cantidad_modelos': cantidad,
                        'puntos_documentados': puntos,
                        'texto_linea_original': linea,
                        'version_candidata': str(info.get('VersionDeclaradaCandidata') or ''),
                        'vigencia_verificada': False,
                        'alcance': 'historico_o_vigencia_no_verificada',
                        'interpretacion_verificada': False,
                    })
                    continue
                # Solo una línea anterior se considera nombre si el texto está
                # en una sección de unidades; nunca deducir nombres por similitud.
                if en_mejoras or _FOLIO.fullmatch(s) or _NO_UNIDAD.match(s):
                    continue
                if (i + 1 < len(lineas) and
                        _PUNTOS_FILA.match(_limpiar_busqueda(lineas[i + 1]).strip())):
                    unidad = s
    return filas, problemas


def PrepararVistaRecuperacion(chunks: dict[str, Any], corpus: dict[str, Any]
                             ) -> tuple[dict[str, Any], dict[str, Any]]:
    if chunks.get('Esquema') != 'wh40k.chunks.universales.v1':
        raise ValueError('Se requiere wh40k.chunks.universales.v1')
    if corpus.get('Esquema') != 'wh40k.documentos.v1':
        raise ValueError('Se requiere wh40k.documentos.v1')
    if not isinstance(chunks.get('Chunks'), list) or not isinstance(corpus.get('Documentos'), list):
        raise ValueError('Chunks o Documentos ausentes')
    original = chunks['Chunks']
    base = corpus['Documentos']
    for x in original:
        _origen_verificado(x, corpus)

    grupos = []
    i = 0
    while i < len(original):
        agrupacion = [original[i]]
        while i + 1 < len(original) and _unir_continuacion(agrupacion[-1], original[i + 1]):
            i += 1
            agrupacion.append(original[i])
        grupos.append(agrupacion)
        i += 1

    vista = []
    avisos = Counter()
    por_ambito = Counter()
    ejemplos = []
    for grupo in grupos:
        primero = grupo[0]
        meta = dict(primero['metadata'])
        if not any(x['metadata']['indexable'] for x in grupo):
            avisos['no_indexable_en_origen'] += 1
            continue
        contenido = ''.join(_origen_verificado(x, corpus) for x in grupo)
        texto = _limpiar_busqueda(contenido)
        if not texto:
            avisos['sin_texto_busqueda'] += 1
            continue
        paginas = {x['metadata']['pagina'] for x in grupo}
        assert len(paginas) == 1
        tipo = meta['tipo_documento']
        disponibles_por_defecto = tipo not in ('puntos', 'campeonato', 'evento')
        riesgos = []
        if any(x['metadata'].get('orden_columnas_no_verificado') for x in grupo):
            riesgos.append('OrdenColumnasNoVerificado')
        if any(x['metadata'].get('tipo_chunk') == 'tabla_puntos_candidata' for x in grupo):
            riesgos.append('TablaPuntosNoVerificada')
        if any(x['metadata'].get('requiere_revision') for x in grupo):
            riesgos.append('RevisionDocumentalPendiente')
        if '\ufffd' in contenido:
            riesgos.append('CaracteresReemplazoEnFuente')
        if len(texto) <= 100:
            riesgos.append('FragmentoCorto')
        for r in riesgos:
            avisos[r] += 1
        meta['seleccion_predeterminada'] = disponibles_por_defecto
        meta['riesgos_preindexacion'] = riesgos
        meta['texto_normalizado_para_busqueda'] = True
        # Prefix in Spanish aids future Spanish cross-language questions;
        # factual text below remains an exact or whitespace-cleaned view.
        titulo_doc = Path(meta['documento']).stem.replace('_', ' ')
        prefijo = f'Documento: {titulo_doc}\nPágina: {meta["pagina"]}'
        if meta.get('seccion_candidata'):
            prefijo += f'\nSección candidata: {meta["seccion_candidata"]}'
        id_vista = ('wh40k_v_' + sha256('|'.join(x['id'] for x in grupo).encode()).hexdigest()[:24])
        vista.append({
            'id': id_vista,
            'texto_embedding': f'{prefijo}\n\n{texto}',
            'texto_original_limpio': texto,
            'metadata': meta,
            'procedencia_chunks': [x['id'] for x in grupo],
            'control': {'documento': meta['documento'], 'pagina': meta['pagina'],
                        'inicio_texto_pdf': grupo[0]['control']['inicio_texto_pdf'],
                        'fin_texto_pdf': grupo[-1]['control']['fin_texto_pdf'],
                        'sha256_fragmento_original': sha256(contenido.encode()).hexdigest()},
        })
        por_ambito[meta['ambito']] += 1
        if len(ejemplos) < 20 and (len(grupo) > 1 or 'TablaPuntosNoVerificada' in riesgos):
            ejemplos.append({'id': id_vista, 'documento': meta['documento'],
                             'pagina': meta['pagina'], 'riesgos': riesgos,
                             'fusionados': len(grupo), 'inicio': texto[:180]})

    puntos, filas_pendientes = _registros_puntos(base)
    ids = [x['id'] for x in vista]
    if len(set(ids)) != len(ids):
        raise ValueError('IDs duplicados en vista de recuperación')
    vistas = {
        'Esquema': 'wh40k.vista.recuperacion.v1',
        'Origen': chunks['Esquema'],
        'Configuracion': {'EnriqueceMetadatos': True, 'NoReescribeFuente': True,
                          'PuntosSonHistoricos': True, 'EmbeddingsGenerados': False},
        'Chunks': vista,
        'RegistrosPuntosCandidatos': puntos,
    }
    audit = {
        'Resumen': {
            'Documentos': len(base),
            'ChunksOriginalesVerificados': len(original),
            'ChunksDeRecuperacion': len(vista),
            'ChunksFusionadosPorContinuacion': sum(len(g) - 1 for g in grupos),
            'ChunksSeleccionPredeterminada': sum(x['metadata']['seleccion_predeterminada'] for x in vista),
            'ChunksSoloBajoConsultaExplicita': sum(not x['metadata']['seleccion_predeterminada'] for x in vista),
            'RegistrosPuntosCandidatos': len(puntos),
            'RegistrosPuntosSinContexto': len(filas_pendientes),
            'Riesgos': dict(sorted(avisos.items())),
            'PorAmbito': dict(sorted(por_ambito.items())),
            'PuedeIndexarYaConGarantiaSemantica': False,
            'VigenciaVerificada': False,
            'UsaGroq': False,
            'UsaChromaDB': False,
        },
        'EjemplosInspeccion': ejemplos,
        'RegistrosPuntosRequierenRevision': filas_pendientes[:40],
        'Limitaciones': [
            'La integridad literal no garantiza el orden de lectura de las columnas.',
            'Los registros numéricos son candidatos extraídos literalmente, sin validar tablas visualmente.',
            'Los puntos del documento de 2025 son históricos y están fuera de la selección predeterminada.',
            'Sin evaluación de recuperación semántica ni prioridad de actualizaciones.',
            'No se interpretan imágenes o diagramas por OCR.',
        ],
    }
    return vistas, audit


def GuardarVista(vista: dict, auditoria: dict, *, salida: Path = SALIDA,
                 salida_auditoria: Path = AUDITORIA, proyecto: Path | None = None,
                 limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict:
    raiz = Path(proyecto or BACKEND.parent).expanduser().resolve()
    archivos = [(Path(salida).expanduser().resolve(), vista),
                (Path(salida_auditoria).expanduser().resolve(), auditoria)]
    if archivos[0][0] == archivos[1][0] or any(not f.is_relative_to(raiz) for f, _ in archivos):
        raise ValueError('Las salidas deben ser diferentes y estar dentro del proyecto')
    bytes_docs = [(ruta, (json.dumps(doc, ensure_ascii=False, indent=2) + '\n').encode()) for ruta, doc in archivos]
    ComprobarPresupuesto(raiz, limite_bytes=limite_bytes,
                         reserva_bytes=sum(len(contenido) for _, contenido in bytes_docs))
    temporales = []
    try:
        for destino, contenido in bytes_docs:
            destino.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile('wb', dir=destino.parent, prefix='.rag_vista_',
                                             suffix='.tmp', delete=False) as f:
                temporales.append(Path(f.name))
                f.write(contenido)
        ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
        for (destino, _), temporal in zip(bytes_docs, temporales):
            os.replace(temporal, destino)
        return ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
    finally:
        for temporal in temporales:
            temporal.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Vista conservadora preindexación RAG: no embeddings')
    parser.add_argument('--chunks', type=Path, default=CHUNKS)
    parser.add_argument('--corpus', type=Path, default=CORPUS)
    parser.add_argument('--salida', type=Path, default=SALIDA)
    parser.add_argument('--auditoria', type=Path, default=AUDITORIA)
    parser.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    parser.add_argument('--limite-gb', type=float, default=5.0)
    args = parser.parse_args()
    if not (0 < args.limite_gb <= 5):
        parser.error('El máximo permitido es 5 GB')
    limite = int(args.limite_gb * 1e9)
    ComprobarPresupuesto(args.proyecto, limite_bytes=limite)
    with args.chunks.open(encoding='utf-8') as f:
        chunks = json.load(f)
    with args.corpus.open(encoding='utf-8') as f:
        corpus = json.load(f)
    vista, auditoria = PrepararVistaRecuperacion(chunks, corpus)
    peso = GuardarVista(vista, auditoria, salida=args.salida,
                       salida_auditoria=args.auditoria, proyecto=args.proyecto,
                       limite_bytes=limite)
    r = auditoria['Resumen']
    print(f'Chunks originales verificados: {r["ChunksOriginalesVerificados"]}')
    print(f'Vista para recuperación: {r["ChunksDeRecuperacion"]}; fusionados: {r["ChunksFusionadosPorContinuacion"]}')
    print(f'Puntos históricos candidatos: {r["RegistrosPuntosCandidatos"]}; sin contexto: {r["RegistrosPuntosSinContexto"]}')
    print(f'Riesgos: {r["Riesgos"]}')
    print(f'Vista: {args.salida}; auditoría: {args.auditoria}')
    print(f'Proyecto: {peso["TotalBytes"] / 1e9:.3f} / {args.limite_gb:.1f} GB')


if __name__ == '__main__':
    main()
