"""Benchmark documental del recuperador RAG, sin embeddings, ChromaDB ni Groq.

Los casos del banco tienen evidencias verificables dentro de VistaRecuperacionRAG.
La búsqueda BM25 es una LINEA BASE LEXICA, no una simulación de búsqueda vectorial.
La misma evaluación admite rankings externos para comparar con ChromaDB después.

Desde Backend/:
    python -m app.Procesamiento.EvaluadorRecuperacionRAG --proyecto ..
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Any

try:
    from .AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
except ImportError:
    from AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO

BACKEND = Path(__file__).resolve().parents[2]
VISTA = BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json'
BANCO = BACKEND / 'evaluacion' / 'BancoPreguntasRAG.json'
SALIDA = BACKEND / 'preprocesos' / 'EvaluacionRecuperacionRAG.json'
_ESQUEMA_BANCO = 'wh40k.banco.recuperacion.v1'
_ESQUEMA_VISTA = 'wh40k.vista.recuperacion.v1'


def _normalizar(texto: str) -> str:
    """Comparaciones de evidencia: equivalencia de espacios, guiones y acentos."""
    descompuesto = unicodedata.normalize('NFKD', texto.casefold())
    sin_acentos = ''.join(c for c in descompuesto if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', sin_acentos.translate(str.maketrans({
        '‑': '-', '–': '-', '—': '-', '−': '-', '’': "'", '“': '"', '”': '"',
    }))).strip()


def _tokens(texto: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', _normalizar(texto))


def _validar_vista(vista: dict) -> dict[str, dict]:
    if vista.get('Esquema') != _ESQUEMA_VISTA or not isinstance(vista.get('Chunks'), list):
        raise ValueError('Se requiere VistaRecuperacionRAG con esquema v1')
    indice = {}
    for c in vista['Chunks']:
        if not isinstance(c, dict) or not isinstance(c.get('id'), str) or not c['id']:
            raise ValueError('Chunk sin identificador')
        if c['id'] in indice:
            raise ValueError('IDs de chunks duplicados')
        if not isinstance(c.get('texto_original_limpio'), str) or not isinstance(c.get('texto_embedding'), str):
            raise ValueError('Chunk sin texto original o texto de embedding')
        m = c.get('metadata')
        if not isinstance(m, dict) or not isinstance(m.get('documento'), str) or type(m.get('pagina')) is not int:
            raise ValueError('Metadatos de procedencia incompletos')
        if type(m.get('seleccion_predeterminada')) is not bool:
            raise ValueError('El ámbito de selección no es explícito')
        indice[c['id']] = c
    return indice


def ResolverBanco(vista: dict, banco: dict) -> list[dict]:
    """Comprueba evidencia por documento + página + TODAS las anclas.

    Si una ancla desapareció o la página cambió, detiene el benchmark: jamás
    considera que un resultado es correcto solo por similitud de palabras.
    """
    indice = _validar_vista(vista)
    if banco.get('Esquema') != _ESQUEMA_BANCO or not isinstance(banco.get('Casos'), list):
        raise ValueError('Banco de preguntas incompatible')
    if not banco['Casos']:
        raise ValueError('El banco de preguntas está vacío')
    ids = set()
    validados = []
    chunks = list(indice.values())
    for caso in banco['Casos']:
        cid = caso.get('id')
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ValueError('ID de caso duplicado o ausente')
        ids.add(cid)
        if caso.get('ambito_consulta') not in ('predeterminado', 'explicito'):
            raise ValueError(f'{cid}: ámbito de consulta inválido')
        if not all(isinstance(caso.get(c), str) and caso[c].strip() for c in ('pregunta_es', 'consulta_en', 'respuesta_referencia')):
            raise ValueError(f'{cid}: se requieren preguntas en español e inglés')
        evidencias = caso.get('evidencias')
        if not isinstance(evidencias, list) or not evidencias:
            raise ValueError(f'{cid}: no tiene evidencias esperadas')
        evidencias_resueltas = []
        for e in evidencias:
            if not isinstance(e, dict) or not isinstance(e.get('documento'), str) or \
               type(e.get('pagina')) is not int or not isinstance(e.get('anclas'), list) or not e['anclas'] or \
               not all(isinstance(s, str) and len(s.strip()) >= 5 for s in e['anclas']):
                raise ValueError(f'{cid}: evidencia incompleta')
            matches = []
            for c in chunks:
                m = c['metadata']
                if (m['documento'] == e['documento'] and m['pagina'] == e['pagina'] and
                    all(_normalizar(a) in _normalizar(c['texto_original_limpio']) for a in e['anclas'])):
                    matches.append(c['id'])
            if not matches:
                raise ValueError(f'{cid}: evidencia NO encontrada en {e["documento"]}, página {e["pagina"]}')
            if caso['ambito_consulta'] == 'predeterminado' and not any(
                indice[i]['metadata']['seleccion_predeterminada'] for i in matches
            ):
                raise ValueError(f'{cid}: evidencia excluida de selección predeterminada')
            evidencias_resueltas.append({'documento': e['documento'], 'pagina': e['pagina'],
                                         'anclas': e['anclas'], 'ids_aceptados': matches})
        validados.append({**caso, '_evidencias_resueltas': evidencias_resueltas})
    return validados


class BuscadorLexico:
    """BM25 mínimo, dependencias cero; NO mide calidad de embeddings ni de Groq."""

    def __init__(self, vista: dict):
        self.chunks = _validar_vista(vista)
        self.terminos = defaultdict(list)
        self.longitud = {}
        self.total = len(self.chunks)
        if not self.total:
            raise ValueError('No hay chunks de recuperación')
        for ident, c in self.chunks.items():
            # Evalúa el mismo texto que se entregaría al generador de embeddings.
            frecuencias = Counter(_tokens(c['texto_embedding']))
            self.longitud[ident] = sum(frecuencias.values())
            for termino, frecuencia in frecuencias.items():
                self.terminos[termino].append((ident, frecuencia))
        self.promedio = max(sum(self.longitud.values()) / self.total, 1)

    def buscar(self, consulta: str, *, ambito: str = 'predeterminado', k: int = 5) -> list[str]:
        if ambito not in ('predeterminado', 'explicito') or not isinstance(k, int) or k < 1:
            raise ValueError('Ámbito o k inválido')
        terminos = set(_tokens(consulta))
        if not terminos:
            return []
        resultados = defaultdict(float)
        for termino in terminos:
            apariciones = self.terminos.get(termino, [])
            if not apariciones:
                continue
            df = len(apariciones)
            idf = math.log(1 + (self.total - df + 0.5) / (df + 0.5))
            for ident, freq in apariciones:
                c = self.chunks[ident]
                if ambito == 'predeterminado' and not c['metadata']['seleccion_predeterminada']:
                    continue
                longitud = self.longitud[ident]
                resultados[ident] += idf * (freq * 2.2) / (
                    freq + 1.2 * (0.25 + 0.75 * longitud / self.promedio)
                )
        return [ident for ident, _ in sorted(resultados.items(), key=lambda v: (-v[1], v[0]))[:k]]


def _metricas(casos_resultado: list[dict], k: int) -> dict:
    n = len(casos_resultado)
    def promedio(clave: str) -> float:
        return round(sum(float(c[clave]) for c in casos_resultado) / n, 4) if n else 0.0
    return {
        'Casos': n,
        'HitCualquierEvidencia@1': promedio('hit_any_1'),
        f'HitCualquierEvidencia@{k}': promedio('hit_any_k'),
        f'HitTodasLasEvidencias@{k}': promedio('hit_all_k'),
        f'CoberturaEvidencias@{k}': promedio('coverage_k'),
        f'MRR@{k}': promedio('rr_k'),
    }


def _evaluar_ranking(caso: dict, ranking: list[str], k: int) -> dict:
    evidencias = caso['_evidencias_resueltas']
    grupos = [set(e['ids_aceptados']) for e in evidencias]
    primer_acierto = next((i for i, ident in enumerate(ranking[:k], 1)
                           if any(ident in grupo for grupo in grupos)), None)
    cobertura = sum(bool(g.intersection(ranking[:k])) for g in grupos) / len(grupos)
    return {
        'id': caso['id'],
        'pregunta_es': caso['pregunta_es'],
        'ambito_consulta': caso['ambito_consulta'],
        'rankings_ids': ranking[:k],
        'evidencias_esperadas': evidencias,
        'hit_any_1': bool(ranking and any(ranking[0] in g for g in grupos)),
        'hit_any_k': primer_acierto is not None,
        'hit_all_k': cobertura == 1.0,
        'coverage_k': cobertura,
        'rr_k': round(1 / primer_acierto, 4) if primer_acierto else 0,
        'primera_posicion_relevante': primer_acierto,
    }


def EvaluarRecuperacion(vista: dict, banco: dict, *, k: int = 5,
                       idioma: str = 'ambos', resultados_externos: dict | None = None) -> dict:
    """Evalúa ranking ES/EN. Con rankings externos usa SOLO IDs del corpus.

    Los resultados externos deben tener:
      {"Esquema":"wh40k.rankings.externos.v1",
       "Resultados":{"ID_CASO":{"es":["chunk_id",...],"en":[...]}}}
    """
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError('k debe ser un entero entre 1 y 100')
    if idioma not in ('es', 'en', 'ambos'):
        raise ValueError('idioma inválido')
    casos = ResolverBanco(vista, banco)
    indice = _validar_vista(vista)
    externo = resultados_externos is not None
    if externo:
        if resultados_externos.get('Esquema') != 'wh40k.rankings.externos.v1' or \
           not isinstance(resultados_externos.get('Resultados'), dict):
            raise ValueError('Formato de rankings externos inválido')
        buscador = None
    else:
        buscador = BuscadorLexico(vista)
    salida = {}
    idiomas = ('es', 'en') if idioma == 'ambos' else (idioma,)
    for idioma_eval in idiomas:
        por_caso = []
        for caso in casos:
            if externo:
                por_id = resultados_externos['Resultados'].get(caso['id'])
                if not isinstance(por_id, dict) or not isinstance(por_id.get(idioma_eval), list):
                    raise ValueError(f'Ranking externo ausente para {caso["id"]}/{idioma_eval}')
                ranking = por_id[idioma_eval]
                if any(not isinstance(i, str) for i in ranking) or len(ranking) != len(set(ranking)) or any(i not in indice for i in ranking):
                    raise ValueError(f'Ranking externo con IDs repetidos o inexistentes: {caso["id"]}')
                if caso['ambito_consulta'] == 'predeterminado' and any(
                    not indice[i]['metadata']['seleccion_predeterminada'] for i in ranking
                ):
                    raise ValueError(f'Se filtró incorrectamente el ámbito: {caso["id"]}')
            else:
                ranking = buscador.buscar(caso['pregunta_es'] if idioma_eval == 'es' else caso['consulta_en'],
                                           ambito=caso['ambito_consulta'], k=k)
            por_caso.append(_evaluar_ranking(caso, ranking, k))
        grupos = {}
        for ambito in ('predeterminado', 'explicito'):
            grupo = [r for r in por_caso if r['ambito_consulta'] == ambito]
            if grupo:
                grupos[ambito] = _metricas(grupo, k)
        salida[idioma_eval] = {'Resumen': _metricas(por_caso, k), 'PorAmbito': grupos,
                               'Casos': por_caso}
    return {
        'Esquema': 'wh40k.evaluacion.recuperacion.v1',
        'OrigenVista': _ESQUEMA_VISTA,
        'OrigenBanco': _ESQUEMA_BANCO,
        'Metodo': 'ranking_externo' if externo else 'BM25_lexico',
        'RankingExterno': externo,
        'GeneraEmbeddings': False,
        'EvaluaRespuestasLLM': False,
        'K': k,
        'TotalCasos': len(casos),
        'DocumentosEnVista': len({x['metadata']['documento'] for x in vista['Chunks']}),
        'Resultados': salida,
        'Limitaciones': [
            'El banco solo evalúa recuperación de evidencia textual, no exactitud de respuestas.',
            'BM25 es una referencia léxica, no calidad vectorial multilingüe.',
            'Las preguntas y las anclas se verificaron contra los chunks, no contra todas las imágenes de los PDF.',
            'Los ejemplos históricos, de eventos o del campeonato requieren consulta explícita.',
            'Las reglas, columnas y tablas sin revisión siguen sin garantía semántica.',
            'La selección y exactitud del benchmark están sujetas a revisión humana.',
        ],
    }


def GuardarEvaluacion(reporte: dict, *, ruta: Path = SALIDA,
                     proyecto: Path | None = None, limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict:
    raiz = Path(proyecto or BACKEND.parent).expanduser().resolve()
    destino = Path(ruta).expanduser().resolve()
    if not destino.is_relative_to(raiz):
        raise ValueError('El reporte debe guardarse dentro del proyecto')
    contenido = (json.dumps(reporte, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    ComprobarPresupuesto(raiz, reserva_bytes=len(contenido), limite_bytes=limite_bytes)
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile('wb', delete=False, dir=destino.parent,
                                         prefix='.rag_eval_', suffix='.tmp') as f:
            temporal = Path(f.name)
            f.write(contenido)
        ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
        os.replace(temporal, destino)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)
    return ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)


def main():
    p = argparse.ArgumentParser(description='Benchmark RAG textual ES/EN antes de ChromaDB')
    p.add_argument('--vista', type=Path, default=VISTA)
    p.add_argument('--banco', type=Path, default=BANCO)
    p.add_argument('--salida', type=Path, default=SALIDA)
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--idioma', choices=('ambos', 'es', 'en'), default='ambos')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--resultados-externos', type=Path)
    p.add_argument('--limite-gb', type=float, default=5.0)
    args = p.parse_args()
    if args.salida.resolve() in {args.vista.resolve(), args.banco.resolve()}:
        p.error('La salida no puede reemplazar la vista ni el banco de evaluación')
    if not 0 < args.limite_gb <= 5:
        p.error('El límite máximo es 5 GB')
    presupuesto = int(args.limite_gb * 1_000_000_000)
    ComprobarPresupuesto(args.proyecto, limite_bytes=presupuesto)
    vista = json.loads(args.vista.read_text(encoding='utf-8'))
    banco = json.loads(args.banco.read_text(encoding='utf-8'))
    externos = json.loads(args.resultados_externos.read_text(encoding='utf-8')) if args.resultados_externos else None
    resultado = EvaluarRecuperacion(vista, banco, k=args.k, idioma=args.idioma,
                                    resultados_externos=externos)
    peso = GuardarEvaluacion(resultado, ruta=args.salida, proyecto=args.proyecto,
                             limite_bytes=presupuesto)
    print(f'Corpus: {resultado["DocumentosEnVista"]} documentos; banco: {resultado["TotalCasos"]} preguntas')
    print(f'Método: {resultado["Metodo"]}; top-{args.k} (solo evidencias, no respuestas)')
    for idioma, resultado_idioma in resultado['Resultados'].items():
        r = resultado_idioma['Resumen']
        print(f'{idioma.upper()}: Hit@{args.k}={r[f"HitCualquierEvidencia@{args.k}"]:.1%}; '
              f'Todas@{args.k}={r[f"HitTodasLasEvidencias@{args.k}"]:.1%}; '
              f'MRR@{args.k}={r[f"MRR@{args.k}"]:.3f}')
    print(f'Reporte: {args.salida}; uso proyecto: {peso["TotalBytes"]/1e9:.3f} / {args.limite_gb:.1f} GB')


if __name__ == '__main__':
    main()
