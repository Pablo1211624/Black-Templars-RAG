"""Benchmark híbrido RAG sobre los mismos 26 casos y las mismas fuentes.

Sin Chroma instalado se puede fusionar los TOP-5 YA GUARDADOS:
    python -m app.Recuperacion.EvaluacionHibridaRAG --proyecto .. --modo reportes

Con .venv-rag y el índice Chroma existente se mide la búsqueda híbrida REAL,
recuperando hasta 20 candidatos por cada método (sin crear otra colección):
    .venv-rag/bin/python -m app.Recuperacion.EvaluacionHibridaRAG --proyecto .. --modo real
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
from app.Procesamiento.EvaluadorRecuperacionRAG import EvaluarRecuperacion, ResolverBanco
from .EmbeddingsLocales import EmbeddingsLocales, MODELO_INICIAL
from .IndiceChromaLocal import BACKEND, COLECCION, HuellaVista, LeerVista, _cliente_local
from .EvaluacionChromaRAG import GuardarReporte
from .RecuperadorHibrido import FusionarRankingsRRF, RecuperadorHibrido


def _resumen_casos(evaluacion: dict, idioma: str) -> dict[str, dict]:
    return {c['id']: c for c in evaluacion['Resultados'][idioma]['Casos']}


def _comprobar_reportes(vista: dict, banco: dict, bm25: dict, chroma: dict, k: int) -> list[dict]:
    """Detiene la comparación si cambió el corpus, el banco o la evidencia."""
    casos = ResolverBanco(vista, banco)
    vector = chroma.get('ResultadosRecuperacion')
    if (chroma.get('Esquema') != 'wh40k.evaluacion.chroma.v1'
            or chroma.get('CorpusSHA256') != HuellaVista(vista)
            or not isinstance(vector, dict) or vector.get('Metodo') != 'ranking_externo'
            or bm25.get('Metodo') != 'BM25_lexico'):
        raise ValueError('Reporte Chroma/BM25 incompatible o de otro corpus')
    for rep in (vector, bm25):
        if rep.get('K') != k or rep.get('TotalCasos') != len(casos) or rep.get('DocumentosEnVista') != len({c['metadata']['documento'] for c in vista['Chunks']}):
            raise ValueError('Los reportes no son comparables con el banco y k actuales')
    by_id = {c['id']: c for c in casos}
    indice = {c['id']: c for c in vista['Chunks']}
    for idioma in ('es', 'en'):
        for rep in (vector, bm25):
            resultado = rep.get('Resultados', {}).get(idioma, {}).get('Casos')
            if not isinstance(resultado, list) or len(resultado) != len(by_id):
                raise ValueError('Faltan casos en uno de los reportes')
            if len({c.get('id') for c in resultado}) != len(by_id) or {c.get('id') for c in resultado} != set(by_id):
                raise ValueError('IDs de preguntas incompletos o duplicados')
            for c in resultado:
                original = by_id[c['id']]
                evidencias = c.get('evidencias_esperadas')
                if (c.get('pregunta_es') != original['pregunta_es'] or
                        c.get('ambito_consulta') != original['ambito_consulta'] or
                        not isinstance(evidencias, list) or
                        [{e['documento'], e['pagina'], tuple(sorted(e['ids_aceptados']))} for e in evidencias]
                        != [{e['documento'], e['pagina'], tuple(sorted(e['ids_aceptados']))}
                            for e in original['_evidencias_resueltas']]):
                    raise ValueError(f'Evidencias cambiadas: {c["id"]}/{idioma}')
                ranking = c.get('rankings_ids')
                if (not isinstance(ranking, list) or len(ranking) > k or
                        any(not isinstance(i, str) or i not in indice for i in ranking) or
                        len(set(ranking)) != len(ranking)):
                    raise ValueError('Ranking original corrupto')
                if c['ambito_consulta'] == 'predeterminado' and any(
                        not indice[i]['metadata']['seleccion_predeterminada'] for i in ranking):
                    raise ValueError('Ranking incluye fuente excluida por ámbito')
    return casos


def _crear_evaluacion(vista: dict, banco: dict, rankings: dict, *, k: int) -> dict:
    externo = {'Esquema': 'wh40k.rankings.externos.v1', 'Resultados': rankings}
    return EvaluarRecuperacion(vista, banco, k=k, idioma='ambos', resultados_externos=externo)


def _comparacion(hibrido: dict, bm25: dict, vector: dict, k: int) -> dict:
    salida = {}
    for idioma in ('es', 'en'):
        h = hibrido['Resultados'][idioma]['Resumen']
        b = bm25['Resultados'][idioma]['Resumen']
        v = vector['Resultados'][idioma]['Resumen']
        claves = (f'HitCualquierEvidencia@{k}', f'HitTodasLasEvidencias@{k}', f'MRR@{k}')
        salida[idioma] = {'Hibrido': h, 'BM25': b, 'ChromaDB': v,
                          'DeltaVsChroma': {x: round(h[x] - v[x], 4) for x in claves},
                          'DeltaVsBM25': {x: round(h[x] - b[x], 4) for x in claves}}
    return salida


def EvaluarFusionReportes(vista: dict, banco: dict, bm25: dict, chroma: dict, *, k: int = 5) -> dict:
    """Evaluación REAL de rankings anteriores, pero LIMITADA al top-k almacenado.

    No hace búsquedas nuevas en Chroma. No es equivalente a 20+20 candidatos.
    """
    casos = _comprobar_reportes(vista, banco, bm25, chroma, k)
    vector = chroma['ResultadosRecuperacion']
    fusion = {}
    for idioma in ('es', 'en'):
        vs = _resumen_casos(vector, idioma)
        bs = _resumen_casos(bm25, idioma)
        for caso in casos:
            cid = caso['id']
            fusion.setdefault(cid, {})[idioma] = [r['id'] for r in FusionarRankingsRRF(
                vs[cid]['rankings_ids'], bs[cid]['rankings_ids'], k=k)]
    evaluacion = _crear_evaluacion(vista, banco, fusion, k=k)
    return {
        'Esquema': 'wh40k.evaluacion.hibrida.v1',
        'Modo': 'fusion_reportes_top5', 'CandidatosPorMetodo': k,
        'Modelo': chroma['Modelo'], 'CorpusSHA256': HuellaVista(vista),
        'Documentos': len({c['metadata']['documento'] for c in vista['Chunks']}),
        'Fusion': 'RRF', 'ConstanteRRF': 60, 'Pesos': {'vector': 1.0, 'bm25': 1.0},
        'Evaluacion': evaluacion, 'Comparacion': _comparacion(evaluacion, bm25, vector, k),
        'UsaGroq': False, 'GeneraRespuestas': False,
        'Limitaciones': [
            'Fusiona únicamente los primeros cinco resultados guardados de cada método.',
            'NO mide aún la recuperación híbrida en vivo con 20 candidatos por método.',
            '26 preguntas no son una garantía de precisión general; requieren revisión humana.',
            'Los puntos históricos y las reglas especiales siguen fuera del ámbito predeterminado.',
            'No verifica vigencia, integridad visual de tablas ni exactitud de respuestas de un LLM.',
        ]
    }


def EvaluarHibridoReal(vista: dict, banco: dict, bm25: dict, chroma: dict,
                       *, buscador: Any, k: int = 5) -> dict:
    """Repite las 52 búsquedas híbridas reales sobre la base ya indexada."""
    casos = _comprobar_reportes(vista, banco, bm25, chroma, k)
    fusion = {}
    for caso in casos:
        fusion[caso['id']] = {}
        for idioma, campo in (('es', 'pregunta_es'), ('en', 'consulta_en')):
            respuestas = buscador.buscar(caso[campo], ambito=caso['ambito_consulta'], k=k)
            fusion[caso['id']][idioma] = [r['id'] for r in respuestas]
    evaluacion = _crear_evaluacion(vista, banco, fusion, k=k)
    return {
        'Esquema': 'wh40k.evaluacion.hibrida.v1', 'Modo': 'hibrido_real',
        'CandidatosPorMetodo': buscador.candidatos,
        'Modelo': buscador.embeddings.nombre, 'CorpusSHA256': HuellaVista(vista),
        'Documentos': len({c['metadata']['documento'] for c in vista['Chunks']}),
        'Fusion': 'RRF', 'ConstanteRRF': buscador.constante_rrf,
        'Pesos': {'vector': buscador.peso_vectorial, 'bm25': buscador.peso_lexico},
        'Evaluacion': evaluacion,
        'Comparacion': _comparacion(evaluacion, bm25, chroma['ResultadosRecuperacion'], k),
        'UsaGroq': False, 'GeneraRespuestas': False,
        'Limitaciones': [
            'Compara un sistema con mayor profundidad de candidatos contra los top-5 guardados.',
            'Repetir la prueba con consultas nuevas antes de optimizar pesos o elegir arquitectura final.',
            'Los puntos históricos y las reglas especiales siguen fuera del ámbito predeterminado.',
            'No verifica vigencia, integridad visual de tablas ni exactitud de respuestas de un LLM.',
        ]
    }


def main() -> None:
    p = argparse.ArgumentParser(description='RAG: comparar recuperación híbrida con BM25 y Chroma')
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--vista', type=Path, default=BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json')
    p.add_argument('--banco', type=Path, default=BACKEND / 'evaluacion' / 'BancoPreguntasRAG.json')
    p.add_argument('--bm25', type=Path, default=BACKEND / 'preprocesos' / 'EvaluacionRecuperacionRAG.json')
    p.add_argument('--chroma', type=Path, default=BACKEND / 'preprocesos' / 'EvaluacionChromaRAG.json')
    p.add_argument('--salida', type=Path, default=BACKEND / 'preprocesos' / 'EvaluacionHibridaRAG.json')
    p.add_argument('--modo', choices=('reportes', 'real'), default='reportes')
    p.add_argument('--candidatos', type=int, default=20)
    p.add_argument('--modelo', default=MODELO_INICIAL)
    p.add_argument('--limite-gb', type=float, default=5.0)
    a = p.parse_args()
    if not 0 < a.limite_gb <= 5:
        p.error('El máximo es 5 GB')
    raiz = a.proyecto.expanduser().resolve()
    if a.salida.resolve() in {a.vista.resolve(), a.banco.resolve(), a.bm25.resolve(), a.chroma.resolve()}:
        p.error('La salida no puede sobrescribir datos de entrada')
    limite = int(a.limite_gb * 1_000_000_000)
    ComprobarPresupuesto(raiz, limite_bytes=limite)
    vista = LeerVista(a.vista)
    banco = json.loads(a.banco.read_text(encoding='utf-8'))
    bm25 = json.loads(a.bm25.read_text(encoding='utf-8'))
    chroma = json.loads(a.chroma.read_text(encoding='utf-8'))
    if a.modo == 'reportes':
        reporte = EvaluarFusionReportes(vista, banco, bm25, chroma)
    else:
        # Verifica la procedencia ANTES de cargar el modelo o consultar Chroma.
        _comprobar_reportes(vista, banco, bm25, chroma, 5)
        embeddings = EmbeddingsLocales(raiz, nombre=a.modelo, limite_bytes=limite)
        cliente = _cliente_local(raiz / 'Backend' / '.chroma_rag')
        col = cliente.get_collection(name=COLECCION)
        buscador = RecuperadorHibrido(vista, coleccion=col, embeddings=embeddings,
                                     candidatos=a.candidatos)
        reporte = EvaluarHibridoReal(vista, banco, bm25, chroma, buscador=buscador)
    GuardarReporte(reporte, a.salida, proyecto=raiz, limite_bytes=limite)
    print(f'Modo: {reporte["Modo"]}; {reporte["Documentos"]} documentos; '
          f'{reporte["CandidatosPorMetodo"]} candidatos por método')
    for idioma, datos in reporte['Comparacion'].items():
        h, b, v = datos['Hibrido'], datos['BM25'], datos['ChromaDB']
        print(f'{idioma.upper()}: Híbrido Hit@5={h["HitCualquierEvidencia@5"]:.1%}, '
              f'Todas@5={h["HitTodasLasEvidencias@5"]:.1%}, MRR@5={h["MRR@5"]:.3f} '
              f'| Chroma={v["HitCualquierEvidencia@5"]:.1%} '
              f'| BM25={b["HitCualquierEvidencia@5"]:.1%}')
    print(f'Reporte: {a.salida}')
    if a.modo == 'reportes':
        print('ATENCIÓN: esta comparación fusiona los rankings TOP-5 GUARDADOS; no ejecuta Chroma.')


if __name__ == '__main__':
    main()
