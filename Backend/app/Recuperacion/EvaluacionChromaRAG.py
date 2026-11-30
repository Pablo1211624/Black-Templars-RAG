"""Ejecuta 26 preguntas contra un Chroma REAL; compara con BM25 anterior.

No llama Groq ni evalúa respuestas generadas. Guarda métricas y rankings.
Desde Backend/:
    python -m app.Recuperacion.EvaluacionChromaRAG --proyecto ..
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
from app.Procesamiento.EvaluadorRecuperacionRAG import EvaluarRecuperacion, ResolverBanco
from .EmbeddingsLocales import EmbeddingsLocales, MODELO_INICIAL
from .IndiceChromaLocal import BACKEND, COLECCION, HuellaVista, LeerVista, BuscarEvidencias, _cliente_local


def CrearRankingsChroma(vista: dict, banco: dict, *, coleccion: Any,
                        embeddings: Any, k: int = 5) -> dict:
    """Usa exactamente el mismo banco y IDs que BM25; filtros respetados."""
    casos = ResolverBanco(vista, banco)
    meta = coleccion.metadata or {}
    if (meta.get('modelo') != embeddings.nombre or meta.get('huella_vista') != HuellaVista(vista)
            or meta.get('estado') != 'listo' or coleccion.count() != len(vista['Chunks'])):
        raise ValueError('Índice desactualizado, incompleto o modelo incompatible')
    resultados = {}
    for caso in casos:
        resultados[caso['id']] = {}
        for idioma, key in (('es', 'pregunta_es'), ('en', 'consulta_en')):
            coincidencias = BuscarEvidencias(caso[key], embeddings=embeddings, coleccion=coleccion,
                                            ambito=caso['ambito_consulta'], k=k)
            resultados[caso['id']][idioma] = [x['id'] for x in coincidencias]
    return {'Esquema': 'wh40k.rankings.externos.v1', 'Resultados': resultados}


def CompararConBM25(vectores: dict, lexico: dict | None, *, k: int) -> dict:
    comparacion = {}
    for idioma in ('es', 'en'):
        v = vectores['Resultados'][idioma]['Resumen']
        b = lexico.get('Resultados', {}).get(idioma, {}).get('Resumen') if lexico else None
        if not b:
            comparacion[idioma] = {'Vectorial': v, 'BM25': None, 'Comparable': False}
            continue
        claves = [f'HitCualquierEvidencia@{k}', f'HitTodasLasEvidencias@{k}', f'MRR@{k}']
        comparacion[idioma] = {
            'Vectorial': v, 'BM25': b,
            'Deltas': {x: round(v[x] - b[x], 4) for x in claves},
            'Comparable': lexico.get('K') == k and lexico.get('TotalCasos') == vectores.get('TotalCasos'),
        }
    return comparacion


def GenerarReporte(vista: dict, banco: dict, *, coleccion: Any,
                   embeddings: Any, lexico: dict | None = None, k: int = 5) -> dict:
    rankings = CrearRankingsChroma(vista, banco, coleccion=coleccion, embeddings=embeddings, k=k)
    evaluacion = EvaluarRecuperacion(vista, banco, k=k, idioma='ambos', resultados_externos=rankings)
    comparacion = CompararConBM25(evaluacion, lexico, k=k)
    return {
        'Esquema': 'wh40k.evaluacion.chroma.v1',
        'Modelo': embeddings.nombre,
        'CorpusSHA256': HuellaVista(vista),
        'Metodo': 'ChromaDB_vectorial_local',
        'GeneraRespuestas': False, 'UsaGroq': False,
        'ResultadosRecuperacion': evaluacion,
        'ComparacionLexica': comparacion,
        'Limitaciones': [
            'Evalúa recuperación sobre 26 preguntas seleccionadas, no exactitud de respuestas.',
            'Model2Vec estático es una opción ligera; no asumir superioridad frente a BM25.',
            'El banco contiene inglés construido específicamente para esas evidencias.',
            'Las reglas, tablas, columnas y vigencia del PDF no se han verificado exhaustivamente.',
        ],
    }


def GuardarReporte(reporte: dict, destino: Path, *, proyecto: Path,
                  limite_bytes: int = LIMITE_BYTES_DEFECTO) -> None:
    raiz = proyecto.expanduser().resolve()
    salida = destino.expanduser().resolve()
    if not salida.is_relative_to(raiz):
        raise ValueError('El reporte debe permanecer dentro del proyecto')
    contenido = (json.dumps(reporte, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    ComprobarPresupuesto(raiz, reserva_bytes=len(contenido), limite_bytes=limite_bytes)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile('wb', delete=False, dir=salida.parent, prefix='.chroma_eval_', suffix='.tmp') as f:
            tmp = Path(f.name)
            f.write(contenido)
        os.replace(tmp, salida)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description='Evaluación local ChromaDB ES/EN: 26 preguntas')
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--vista', type=Path, default=BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json')
    p.add_argument('--banco', type=Path, default=BACKEND / 'evaluacion' / 'BancoPreguntasRAG.json')
    p.add_argument('--bm25', type=Path, default=BACKEND / 'preprocesos' / 'EvaluacionRecuperacionRAG.json')
    p.add_argument('--salida', type=Path, default=BACKEND / 'preprocesos' / 'EvaluacionChromaRAG.json')
    p.add_argument('--modelo', default=MODELO_INICIAL)
    p.add_argument('--limite-gb', type=float, default=5.0)
    a = p.parse_args()
    if not 0 < a.limite_gb <= 5:
        p.error('El límite máximo es 5 GB')
    limite = int(a.limite_gb * 1_000_000_000)
    raiz = a.proyecto.expanduser().resolve()
    ComprobarPresupuesto(raiz, limite_bytes=limite)
    vista = LeerVista(a.vista)
    banco = json.loads(a.banco.read_text(encoding='utf-8'))
    lexico = json.loads(a.bm25.read_text(encoding='utf-8')) if a.bm25.exists() else None
    embeddings = EmbeddingsLocales(raiz, nombre=a.modelo, limite_bytes=limite)
    cliente = _cliente_local((raiz / 'Backend' / '.chroma_rag').resolve())
    coleccion = cliente.get_collection(name=COLECCION)
    reporte = GenerarReporte(vista, banco, coleccion=coleccion, embeddings=embeddings,
                             lexico=lexico, k=5)
    GuardarReporte(reporte, a.salida, proyecto=raiz, limite_bytes=limite)
    print('Comparación top-5: Model2Vec + ChromaDB frente al BM25 léxico previo')
    for idioma, datos in reporte['ComparacionLexica'].items():
        v = datos['Vectorial']
        b = datos['BM25']
        print(f'{idioma.upper()}: vector Hit@5={v["HitCualquierEvidencia@5"]:.1%}; '
              f'Todas@5={v["HitTodasLasEvidencias@5"]:.1%}; MRR@5={v["MRR@5"]:.3f}; '
              f'BM25 Hit@5={b["HitCualquierEvidencia@5"]:.1%}' if b else f'{idioma.upper()}: BM25 no disponible')
    print(f'Reporte: {a.salida}')


if __name__ == '__main__':
    main()
