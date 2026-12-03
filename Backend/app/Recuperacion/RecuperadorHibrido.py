"""Recuperación híbrida para el RAG: BM25 local + ChromaDB + fusión RRF.

Trabaja sobre VistaRecuperacionRAG.json e índice Chroma ya existentes.
No genera reglas, no contacta a Groq, no reindexa ni duplica vectores.

Desde Backend/:
    .venv-rag/bin/python -m app.Recuperacion.RecuperadorHibrido \
        --proyecto .. --consulta '¿Cuándo puedo usar la misma estratagema?'
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
from .RerankerLocal import RerankerCrossEncoder, ReordenarCandidatos
from .ConsultasMultilingue import AmpliarConsultaLexica

from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
from app.Procesamiento.EvaluadorRecuperacionRAG import BuscadorLexico
from .EmbeddingsLocales import EmbeddingsLocales, MODELO_INICIAL
from .IndiceChromaLocal import (BACKEND, COLECCION, BuscarEvidencias,
                                HuellaVista, LeerVista, _cliente_local)


def _verificar_ranking(ids: list[str], nombre: str) -> None:
    if not isinstance(ids, list) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError(f'{nombre}: se requieren IDs no vacíos')
    if len(ids) != len(set(ids)):
        raise ValueError(f'{nombre}: IDs repetidos')


def FusionarRankingsRRF(vectoriales: list[str], lexicales: list[str], *, k: int = 5,
                         constante: int = 60, peso_vectorial: float = 1.0,
                         peso_lexico: float = 1.0) -> list[dict]:
    """Reciprocal Rank Fusion determinista; no requiere calibrar distancias BM25/vector.

    La lista conserva la procedencia y rango en ambos buscadores. Solo fusiona
    IDs que se hayan recuperado: no inventa un resultado ausente.
    """
    _verificar_ranking(vectoriales, 'vectoriales')
    _verificar_ranking(lexicales, 'lexicales')
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError('k debe estar entre 1 y 100')
    if type(constante) is not int or not 1 <= constante <= 1000:
        raise ValueError('constante RRF inválida')
    for peso in (peso_vectorial, peso_lexico):
        if isinstance(peso, bool) or not isinstance(peso, (int, float)) or not math.isfinite(peso) or peso <= 0:
            raise ValueError('Los pesos RRF deben ser positivos y finitos')
    scores: dict[str, float] = {}
    pv = {ident: i for i, ident in enumerate(vectoriales, 1)}
    pl = {ident: i for i, ident in enumerate(lexicales, 1)}
    for ident, posicion in pv.items():
        scores[ident] = scores.get(ident, 0.0) + peso_vectorial / (constante + posicion)
    for ident, posicion in pl.items():
        scores[ident] = scores.get(ident, 0.0) + peso_lexico / (constante + posicion)
    # En empates, prioriza coincidencia en ambas fuentes; luego rangos y el ID.
    orden = sorted(scores, key=lambda ident: (-scores[ident],
                    -(int(ident in pv) + int(ident in pl)), pv.get(ident, 10**9),
                    pl.get(ident, 10**9), ident))
    return [{'id': ident, 'puntaje_rrf': scores[ident],
             'posicion_vectorial': pv.get(ident), 'posicion_bm25': pl.get(ident)}
            for ident in orden[:k]]


class RecuperadorHibrido:
    """Búsqueda de lectura solamente, compatible con las fuentes de v1.

    BM25 indexa en memoria la vista (no persiste un segundo índice).
    Chroma debe pertenecer exactamente a la misma huella y modelo.
    """

    def __init__(self, vista: dict, *, coleccion: Any, embeddings: Any,
                 candidatos: int = 20, constante_rrf: int = 60,
                 peso_vectorial: float = 1.0, peso_lexico: float = 1.0,
                 reranker: Any = None, rerank_top: int = 30):
        if type(rerank_top) is not int or not 1 <= rerank_top <= 100:
            raise ValueError('rerank_top debe estar entre 1 y 100')
        if reranker is not None and not callable(getattr(reranker, 'predict', None)):
            raise ValueError('El reranker debe implementar predict(pares)')
        if type(candidatos) is not int or not 5 <= candidatos <= 100:
            raise ValueError('candidatos debe estar entre 5 y 100')
        self.lexico = BuscadorLexico(vista)  # valida IDs y metadatos
        self.chunks = self.lexico.chunks
        self.coleccion = coleccion
        self.embeddings = embeddings
        self.candidatos = candidatos
        self.constante_rrf = constante_rrf
        self.peso_vectorial = peso_vectorial
        self.peso_lexico = peso_lexico
        self.reranker = reranker
        self.rerank_top = rerank_top
        # Comprueba configuración RRF sin iniciar consultas.
        FusionarRankingsRRF([], [], constante=constante_rrf,
                            peso_vectorial=peso_vectorial, peso_lexico=peso_lexico)
        meta = coleccion.metadata or {}
        if (meta.get('modelo') != embeddings.nombre or
                meta.get('huella_vista') != HuellaVista(vista) or
                meta.get('estado') != 'listo' or
                coleccion.count() != len(self.chunks)):
            raise ValueError('Índice Chroma incorrecto, incompleto o con otra vista/modelo')

    def buscar(self, consulta: str, *, ambito: str = 'predeterminado', k: int = 5) -> list[dict]:
        if not isinstance(consulta, str) or not consulta.strip():
            raise ValueError('Consulta vacía')
        if ambito not in ('predeterminado', 'explicito'):
            raise ValueError('Ámbito de consulta inválido')
        if type(k) is not int or not 1 <= k <= self.candidatos:
            raise ValueError('k debe estar entre 1 y candidatos')
        resultados_vec = BuscarEvidencias(consulta, embeddings=self.embeddings,
                                        coleccion=self.coleccion,
                                        ambito=ambito, k=self.candidatos)
        ids_vec = [x['id'] for x in resultados_vec]
        # BM25 es léxico: expandimos términos ES→EN sin alterar la consulta
        # que recibe ChromaDB (multilingüe) ni el reranker.
        consulta_lexica = AmpliarConsultaLexica(consulta)
        ids_lex = self.lexico.buscar(consulta_lexica, ambito=ambito, k=self.candidatos)
        # Nunca permitir que un error de filtrado incluya material fuera del ámbito.
        for ident in ids_vec + ids_lex:
            if ident not in self.chunks:
                raise ValueError('El recuperador devolvió un ID ajeno al corpus')
            if ambito == 'predeterminado' and not self.chunks[ident]['metadata']['seleccion_predeterminada']:
                raise ValueError('Resultado ajeno al ámbito predeterminado')
        fusion = FusionarRankingsRRF(ids_vec, ids_lex,
                                    k=min(100, max(k, self.rerank_top)) if self.reranker is not None else k,
                                    constante=self.constante_rrf,
                                    peso_vectorial=self.peso_vectorial,
                                    peso_lexico=self.peso_lexico)
        hallazgos = [{**r, 'texto': self.chunks[r['id']]['texto_original_limpio'],
                      'metadata': self.chunks[r['id']]['metadata'],
                      'procedencia_chunks': self.chunks[r['id']].get('procedencia_chunks', [])}
                     for r in fusion]
        if self.reranker is not None:
            # Reordenar únicamente evidencia ya recuperada y autorizada.
            # Mantener RRF como mecanismo de desempate y retorno.
            hallazgos = ReordenarCandidatos(consulta, hallazgos[:max(k, self.rerank_top)],
                                           reranker=self.reranker)
        return hallazgos[:k]


def main() -> None:
    p = argparse.ArgumentParser(description='Consulta híbrida BM25 + ChromaDB, sin Groq')
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--vista', type=Path, default=BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json')
    p.add_argument('--consulta', required=True)
    p.add_argument('--ambito', choices=('predeterminado', 'explicito'), default='predeterminado')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--candidatos', type=int, default=20)
    p.add_argument('--modelo', default=MODELO_INICIAL)
    p.add_argument('--reranker', choices=('ninguno', 'cross-encoder'), default='ninguno')
    p.add_argument('--rerank-top', type=int, default=30)
    a = p.parse_args()
    raiz = a.proyecto.expanduser().resolve()
    ComprobarPresupuesto(raiz, limite_bytes=LIMITE_BYTES_DEFECTO)
    vista = LeerVista(a.vista)
    modelo = EmbeddingsLocales(raiz, nombre=a.modelo)
    cliente = _cliente_local(raiz / 'Backend' / '.chroma_rag')
    col = cliente.get_collection(name=COLECCION)
    reranker = RerankerCrossEncoder(raiz) if a.reranker == 'cross-encoder' else None
    buscador = RecuperadorHibrido(vista, coleccion=col, embeddings=modelo,
                                 candidatos=a.candidatos, reranker=reranker,
                                 rerank_top=a.rerank_top)
    for i, hallazgo in enumerate(buscador.buscar(a.consulta, ambito=a.ambito, k=a.k), 1):
        m = hallazgo['metadata']
        print(f'{i}. {m["documento"]} · página {m["pagina"]} · chunk {hallazgo["id"]}')
        extra = f'; rerank={hallazgo["puntaje_rerank"]:.5f}' if 'puntaje_rerank' in hallazgo else ''
        print(f'   RRF={hallazgo["puntaje_rrf"]:.5f}; vector={hallazgo["posicion_vectorial"]}; BM25={hallazgo["posicion_bm25"]}{extra}')
        print('   ' + hallazgo['texto'].replace('\n', ' ')[:220])
    print('Salida: fragmentos de evidencia; NO es respuesta generada ni garantiza vigencia.')


if __name__ == '__main__':
    main()
