"""Chunking documental universal del RAG Warhammer 40K, sin LLM ni simulación.

Entrada: preprocesos/DocumentosProcesados.json (esquema wh40k.documentos.v1).
Salida:  preprocesos/ChunksUniversales.json y AuditoriaChunksUniversales.json.

Diseño conservador: cada chunk referencia un intervalo exacto del TextoPDF
original; los intervalos reconstruyen cada página sin pérdidas ni duplicados.
Los títulos y las tipologías son *candidatos*, no interpretaciones oficiales.
Las preguntas y respuestas se mantienen juntas; las reglas WHEN/TARGET/EFFECT
se agrupan cuando la estructura lo permite. Las tablas y columnas potencialmente
ambiguas se señalan explícitamente para evaluación posterior.

Desde Backend/:
 python -m app.Procesamiento.GeneradorChunksUniversales --proyecto ..
"""
from __future__ import annotations

import argparse
from collections import Counter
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
ENTRADA = BACKEND / 'preprocesos' / 'DocumentosProcesados.json'
SALIDA = BACKEND / 'preprocesos' / 'ChunksUniversales.json'
AUDITORIA = BACKEND / 'preprocesos' / 'AuditoriaChunksUniversales.json'

_PREGUNTA = re.compile(r'^\s*(?:Q|QUESTION)\s*[:.]\s*', re.I)
_RESPUESTA = re.compile(r'^\s*(?:A|ANSWER)\s*[:.]\s*', re.I)
_REFERENCIA = re.compile(r'^\s*\d{1,3}(?:\.\d{1,3}){1,4}(?:\s*\(.*\))?\s*$')
_CAMPO = re.compile(r'^\s*(?:WHEN|TARGET|EFFECT|RESTRICTIONS?|BEFORE MOVING|AFTER MOVING)\s*:', re.I)
_PUNTOS = re.compile(r'\b\d{1,5}\s*pts\b', re.I)
_FOLIO = re.compile(r'^\s*\d{1,3}\s*$')
_REGLA_CAMBIO = re.compile(r'\b(?:change to|replace with|add restriction|change the|remove the|instead read)\s*:', re.I)
_NO_TITULO = {'WHEN', 'TARGET', 'EFFECT', 'RESTRICTIONS', 'FACTION KEYWORDS',
              'KEYWORDS', 'CORE', 'FACTION', 'MAXIMUM DISTANCE', 'ELIGIBLE IF',
              'BEFORE MOVING', 'AFTER MOVING', 'WHILE MOVING'}


def _limpio(texto: str) -> str:
    """Texto apto para embeddings, sin inventar información; fuente intacta en JSON."""
    return re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', ' ', texto).strip()


def _lineas(texto: str) -> list[tuple[int, int, str]]:
    lineas = []
    inicio = 0
    for parte in texto.splitlines(keepends=True):
        fin = inicio + len(parte)
        lineas.append((inicio, fin, _limpio(parte).strip()))
        inicio = fin
    if inicio != len(texto):  # cubre separadores raros de Unicode
        lineas.append((inicio, len(texto), _limpio(texto[inicio:])))
    return lineas


def _titulo_fuerte(linea: str) -> bool:
    """Solo patrones textuales conservadores; ignora 'encabezado_candidato'."""
    s = linea.strip()
    if len(s) < 5 or len(s) > 95 or _FOLIO.fullmatch(s):
        return False
    if _PREGUNTA.match(s) or _RESPUESTA.match(s) or _CAMPO.match(s):
        return False
    if re.match(r'^(?:CODEX|INDEX)\s*:', s, re.I):
        return True
    if s.endswith(':') or s.startswith(('▪', '■', '•', '►', '▫')):
        return False
    if len(s.split()) > 12:
        return False
    letras = [c for c in s if c.isalpha()]
    if len(letras) < 4 or any(c.islower() for c in letras):
        return False
    if s.split()[0].rstrip(':').upper() in _NO_TITULO:
        return False
    if 'STRATAGEM' in s and len(s.split()) <= 7:
        # Descriptor del estratagema, no el inicio de una nueva regla.
        return False
    return True


def _indices_protegidos(lineas: list[tuple[int, int, str]]) -> set[int]:
    """Evita romper parejas Q/A por títulos intercalados en su enunciado."""
    protegidos = set()
    preguntas = [i for i, (_, _, t) in enumerate(lineas) if _PREGUNTA.match(t)]
    for pos, i in enumerate(preguntas):
        sig = preguntas[pos + 1] if pos + 1 < len(preguntas) else len(lineas)
        respuestas = [j for j in range(i + 1, sig) if _RESPUESTA.match(lineas[j][2])]
        if not respuestas:
            continue
        r = respuestas[0]
        # Las preguntas y la respuesta (incluido texto multilínea) son indivisibles
        # hasta el siguiente Q o encabezado *después* de la respuesta.
        fin = sig
        for j in range(r + 1, sig):
            if _titulo_fuerte(lineas[j][2]):
                fin = j
                break
        protegidos.update(range(i + 1, fin))
    return protegidos


def _anclas(texto: str) -> list[int]:
    lineas = _lineas(texto)
    protegidos = _indices_protegidos(lineas)
    anclas = {0, len(texto)}
    for i, (inicio, _, linea) in enumerate(lineas):
        if i == 0 or i in protegidos:
            continue
        if _PREGUNTA.match(linea):
            inicio_ref = i - 1
            if inicio_ref >= 0 and _REFERENCIA.fullmatch(lineas[inicio_ref][2]):
                anclas.add(lineas[inicio_ref][0])
            else:
                anclas.add(inicio)
        elif _titulo_fuerte(linea):
            anclas.add(inicio)
    return sorted(anclas)


def _tipo_fragmento(texto: str, tipo_documento: str) -> str:
    limpio = _limpio(texto)
    preguntas = re.search(r'(?m)^\s*(?:Q|QUESTION)\s*[:.]', limpio, re.I)
    respuestas = re.search(r'(?m)^\s*(?:A|ANSWER)\s*[:.]', limpio, re.I)
    if preguntas:
        return 'pregunta_respuesta' if respuestas and respuestas.start() > preguntas.start() else 'pregunta_sin_respuesta'
    when = re.search(r'(?mi)^\s*WHEN\s*:', limpio)
    target = re.search(r'(?mi)^\s*TARGET\s*:', limpio)
    effect = re.search(r'(?mi)^\s*EFFECT\s*:', limpio)
    if when and target and effect and when.start() < target.start() < effect.start():
        return 'estratagema'
    if tipo_documento == 'puntos' and _PUNTOS.search(limpio):
        return 'tabla_puntos_candidata'
    if tipo_documento in ('actualizacion', 'campeonato') and _REGLA_CAMBIO.search(limpio):
        return 'actualizacion_regla'
    if _CAMPO.search(limpio) or _REGLA_CAMBIO.search(limpio):
        return 'regla'
    return 'texto_general'


def _cortes_por_lineas(texto: str, inicio: int, fin: int, maximo: int) -> list[tuple[int, int]]:
    """Divide solo texto ordinario. Se conserva la fuente exacta y su cobertura."""
    if fin - inicio <= maximo:
        return [(inicio, fin)]
    saltos = [m.end() + inicio for m in re.finditer('\n', texto[inicio:fin])]
    salidas = []
    cursor = inicio
    while cursor < fin:
        if fin - cursor <= maximo:
            salidas.append((cursor, fin))
            break
        candidatos = [p for p in saltos if cursor < p <= cursor + maximo]
        if candidatos:
            corte = candidatos[-1]
        else:
            # Línea sin saltos demasiado larga: se conserva íntegra y se marca.
            corte = next((p for p in saltos if p > cursor), fin)
        if corte <= cursor:
            raise RuntimeError('Corte sin avance')
        salidas.append((cursor, corte))
        cursor = corte
    return salidas


def _particionar(texto: str, *, tipo_documento: str, maximo: int) -> list[tuple[int, int, str]]:
    """Partición contigua; no agrega duplicación de overlap al material fuente."""
    if not texto:
        return []
    puntos = _anclas(texto)
    segmentos = []
    for a, b in zip(puntos, puntos[1:]):
        if a == b:
            continue
        clase = _tipo_fragmento(texto[a:b], tipo_documento)
        # Evitar un chunk aislado de título o referencia sin su regla posterior.
        if segmentos and len(_limpio(texto[segmentos[-1][0]:segmentos[-1][1]])) < 45 and segmentos[-1][2] not in ('pregunta_respuesta', 'estratagema'):
            prev = segmentos.pop()
            a = prev[0]
            clase = _tipo_fragmento(texto[a:b], tipo_documento)
        segmentos.append((a, b, clase))
    # La clasificación de FAQs requiere no absorber el Q siguiente. Nunca
    # dividir internamente QA o estratagemas, aunque sean extensos.
    resultado = []
    for a, b, clase in segmentos:
        if clase in ('pregunta_respuesta', 'pregunta_sin_respuesta', 'estratagema'):
            resultado.append((a, b, clase))
        else:
            for x, y in _cortes_por_lineas(texto, a, b, maximo):
                resultado.append((x, y, _tipo_fragmento(texto[x:y], tipo_documento)))
    return resultado


def _ambito(tipo: str) -> str:
    return {
        'puntos': 'historico_o_vigencia_no_verificada',
        'campeonato': 'campeonato_especifico',
        'evento': 'evento_complementario',
        'actualizacion': 'actualizacion_pendiente_verificar',
        'faccion': 'reglas_de_faccion',
        'reglas_generales': 'reglas_generales',
    }.get(tipo, 'no_clasificado')


def GenerarChunksUniversales(corpus: dict[str, Any], *, max_caracteres: int = 2400
                            ) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(corpus, dict) or corpus.get('Esquema') != 'wh40k.documentos.v1':
        raise ValueError('Entrada incompatible: se requiere wh40k.documentos.v1')
    documentos = corpus.get('Documentos')
    if not isinstance(documentos, list) or not documentos:
        raise ValueError('Se necesita un corpus con al menos un documento')
    if type(max_caracteres) is not int or not 300 <= max_caracteres <= 20000:
        raise ValueError('max_caracteres debe ser entero entre 300 y 20000')

    chunks = []
    ids = set()
    problemas = []
    revision_visual = []
    tipos = Counter()
    cobertura = 0
    paginas_total = 0
    revisiones = Counter()
    detalles = []
    for ind_doc, doc in enumerate(documentos):
        if not isinstance(doc, dict) or not isinstance(doc.get('Fuente'), dict) or not isinstance(doc.get('Paginas'), list):
            raise ValueError('Documento mal formado: faltan Fuente/Paginas')
        fuente = doc['Fuente']
        ruta, digest = fuente.get('RutaRelativa'), fuente.get('SHA256')
        tipo = fuente.get('TipoCandidato', 'general_no_clasificado')
        if not isinstance(ruta, str) or not ruta or not isinstance(digest, str) or not digest:
            raise ValueError('Documento sin ruta o SHA256 de fuente')
        paginas_doc = 0
        chunk_doc = 0
        for pagina in doc['Paginas']:
            paginas_total += 1
            paginas_doc += 1
            numero = pagina['PaginaPDF']
            texto = pagina['TextoPDF']
            if type(numero) is not int or numero < 1 or not isinstance(texto, str):
                raise ValueError('Página sin número válido o TextoPDF')
            if not texto.strip():
                revision_visual.append({'Documento': ruta, 'PaginaPDF': numero,
                                        'Motivo': 'sin_texto_util', 'ImagenesReferenciadas': pagina.get('ImagenesReferenciadas', 0)})
                if texto:
                    # Folio / saltos no indexables; conservar para reconstrucción.
                    pass
                else:
                    continue
            # El origen es la cadena exacta que extrajo el lector PDF.
            # Mantener el último título como contexto para chunks secundarios
            # evita perder la sección cuando un párrafo extenso se fragmenta.
            titulos_pagina = [(inicio, linea) for inicio, _, linea in _lineas(texto)
                              if _titulo_fuerte(linea)]
            partes = _particionar(texto, tipo_documento=tipo, maximo=max_caracteres)
            reconstruido = ''.join(texto[a:b] for a, b, _ in partes)
            if reconstruido != texto:
                problemas.append({'Documento': ruta, 'PaginaPDF': numero, 'Error': 'NoReconstruyeTextoPDF'})
            for a, b, clase in partes:
                original = texto[a:b]
                contenido = _limpio(original)
                indexable = bool(contenido and not _FOLIO.fullmatch(contenido))
                largo = len(contenido)
                extenso = largo > max_caracteres
                qa_incompleta = clase == 'pregunta_sin_respuesta'
                tiene_columnas = bool(pagina.get('Lectura', {}).get('PosibleDobleColumna'))
                candidata_tabla = clase == 'tabla_puntos_candidata'
                if extenso:
                    revisiones['chunk_extenso'] += 1
                if qa_incompleta:
                    revisiones['pregunta_sin_respuesta'] += 1
                if tiene_columnas:
                    revisiones['orden_columnas_no_verificado'] += 1
                if candidata_tabla:
                    revisiones['tabla_no_reconstruida'] += 1
                # No afirmar ni deducir vigencia oficial de una versión candidata.
                ident = 'wh40k_u_' + sha256(f'{ruta}|{digest}|{numero}|{a}|{b}|{original}'.encode('utf-8')).hexdigest()[:24]
                if ident in ids:
                    problemas.append({'Documento': ruta, 'PaginaPDF': numero, 'Error': 'IdDuplicado'})
                ids.add(ident)
                titulo = next((x.strip() for x in original.splitlines()
                               if _titulo_fuerte(_limpio(x).strip())), '')
                if not titulo:
                    titulo = next((t for pos, t in reversed(titulos_pagina) if pos <= a), '')
                meta = {
                    'documento': ruta,
                    'sha256_documento': digest,
                    'tipo_documento': tipo,
                    'ambito': _ambito(tipo),
                    'version_candidata': str(fuente.get('VersionDeclaradaCandidata') or ''),
                    'vigencia_verificada': bool(fuente.get('VigenciaVerificada') is True),
                    'pagina': numero,
                    'seccion_candidata': titulo[:95],
                    'tipo_chunk': clase,
                    'indexable': indexable,
                    'requiere_revision': extenso or qa_incompleta or candidata_tabla,
                    'orden_columnas_no_verificado': tiene_columnas,
                }
                chunks.append({
                    'id': ident,
                    'contenido': contenido,
                    'metadata': meta,
                    'control': {
                        'indice_documento': ind_doc,
                        'pagina_pdf': numero,
                        'inicio_texto_pdf': a,
                        'fin_texto_pdf': b,
                        'sha256_fragmento_original': sha256(original.encode('utf-8')).hexdigest(),
                        'caracteres_originales': b - a,
                        'advertencias': (["ChunkExtenso" ] if extenso else []) +
                                         (["PreguntaSinRespuesta"] if qa_incompleta else []) +
                                         (["TablaNoReconstruida"] if candidata_tabla else []) +
                                         (["OrdenColumnasNoVerificado"] if tiene_columnas else []),
                    },
                })
                tipos[clase] += 1
                chunk_doc += 1
                cobertura += len(original)
        detalles.append({'Documento': ruta, 'Paginas': paginas_doc, 'Chunks': chunk_doc})
    auditoria = {
        'Resumen': {
            'Documentos': len(documentos),
            'Paginas': paginas_total,
            'Chunks': len(chunks),
            'ChunksIndexables': sum(x['metadata']['indexable'] for x in chunks),
            'CaracteresFuenteRecorridos': cobertura,
            'CaracteresFuenteEsperados': sum(len(p['TextoPDF']) for d in documentos for p in d['Paginas']),
            'CoberturaExacta': not problemas and cobertura == sum(len(p['TextoPDF']) for d in documentos for p in d['Paginas']),
            'PaginasSinTextoUtil': len(revision_visual),
            'TiposChunks': dict(sorted(tipos.items())),
            'Advertencias': dict(sorted(revisiones.items())),
            'GeneracionRespuestas': False,
            'UsaGroq': False,
            'UsaEmbeddings': False,
            'UsaChromaDB': False,
            'CalidadRecuperacionEvaluada': False,
            'VigenciaReglasVerificada': False,
        },
        'Documentos': detalles,
        'ProblemasIntegridad': problemas,
        'PaginasRequierenRevisionVisual': revision_visual,
        'Limitaciones': [
            'Cubre el TextoPDF extraído, no gráficos ni tablas rasterizadas.',
            'La distinción de títulos, preguntas, estratagemas y tablas es heurística.',
            'Las tablas de puntos están señaladas como candidatas: no se validan sus filas.',
            'El orden de lectura de páginas con columnas no está verificado semánticamente.',
            'No se comprueba actualidad ni precedencia de reglas.',
            'No se ha medido precisión o recall del recuperador RAG.',
        ],
    }
    resultado = {'Esquema': 'wh40k.chunks.universales.v1',
                 'Origen': corpus['Esquema'],
                 'Configuracion': {'MaxCaracteres': max_caracteres, 'Overlap': 0,
                                   'FuenteTexto': 'Paginas.TextoPDF'},
                 'Chunks': chunks}
    return resultado, auditoria


def GuardarChunksUniversales(resultado: dict[str, Any], auditoria: dict[str, Any], *,
                             salida: str | Path = SALIDA, salida_auditoria: str | Path = AUDITORIA,
                             raiz: str | Path | None = None,
                             limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict[str, Any]:
    raiz = Path(raiz or BACKEND.parent).expanduser().resolve()
    salida = Path(salida).expanduser().resolve()
    salida_auditoria = Path(salida_auditoria).expanduser().resolve()
    if salida == salida_auditoria:
        raise ValueError('Las salidas deben ser diferentes')
    if not salida.is_relative_to(raiz) or not salida_auditoria.is_relative_to(raiz):
        raise ValueError('Las salidas deben estar dentro del proyecto para controlar los 5 GB')
    # Medimos todos los archivos del proyecto, incluyendo .venv y .git.
    datos = [(salida, json.dumps(resultado, ensure_ascii=False, indent=2).encode('utf-8') + b'\n'),
             (salida_auditoria, json.dumps(auditoria, ensure_ascii=False, indent=2).encode('utf-8') + b'\n')]
    ComprobarPresupuesto(raiz, limite_bytes=limite_bytes,
                         reserva_bytes=sum(len(b) for _, b in datos))
    # Para mantener intactas las salidas anteriores en caso de error, se
    # preparan ambos temporales antes de sustituir los archivos existentes.
    temporales = []
    try:
        for destino, bytes_json in datos:
            destino.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='wb', dir=destino.parent,
                                             prefix='.rag_chunk_', suffix='.tmp', delete=False) as f:
                tmp = Path(f.name)
                temporales.append(tmp)
                f.write(bytes_json)
        ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
        for (destino, _), tmp in zip(datos, temporales):
            os.replace(tmp, destino)
        return ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
    finally:
        for tmp in temporales:
            tmp.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description='Chunking semántico universal sobre los PDF ya extraídos')
    p.add_argument('--entrada', type=Path, default=ENTRADA)
    p.add_argument('--salida', type=Path, default=SALIDA)
    p.add_argument('--auditoria', type=Path, default=AUDITORIA)
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--max-caracteres', type=int, default=2400)
    p.add_argument('--limite-gb', type=float, default=5.0)
    args = p.parse_args()
    if not 0 < args.limite_gb <= 5.0:
        p.error('--limite-gb debe estar entre 0 y 5')
    ComprobarPresupuesto(args.proyecto, limite_bytes=int(args.limite_gb * 1e9))
    with args.entrada.open(encoding='utf-8') as f:
        corpus = json.load(f)
    salida, auditoria = GenerarChunksUniversales(corpus, max_caracteres=args.max_caracteres)
    if not auditoria['Resumen']['CoberturaExacta']:
        raise RuntimeError('La auditoría detectó pérdida o duplicación de texto: no se guardaron chunks')
    tam = GuardarChunksUniversales(salida, auditoria, salida=args.salida,
                                  salida_auditoria=args.auditoria,
                                  raiz=args.proyecto, limite_bytes=int(args.limite_gb * 1e9))
    r = auditoria['Resumen']
    print(f'Documentos: {r["Documentos"]}; páginas: {r["Paginas"]}; chunks: {r["Chunks"]}')
    print(f'Cobertura exacta de TextoPDF: {r["CoberturaExacta"]}')
    print(f'Indexables: {r["ChunksIndexables"]}; páginas sin texto útil: {r["PaginasSinTextoUtil"]}')
    print(f'Advertencias: {r["Advertencias"]}')
    print(f'Chunks: {args.salida}')
    print(f'Auditoría: {args.auditoria}')
    print(f'Tamaño total del proyecto: {tam["TotalBytes"] / 1e9:.3f} / {args.limite_gb:.1f} GB')


if __name__ == '__main__':
    main()
