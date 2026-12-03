"""Reranking local optativo sobre candidatos que ya pasaron los filtros de ámbito.

CrossEncoder puntúa pares (consulta, fragmento) sin alterar ChromaDB.
La primera ejecución del modelo requiere descargar sus pesos; las posteriores
usan la caché del proyecto. La puntuación NO es probabilidad de corrección.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

MODELO_RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


class RerankerCrossEncoder:
    """Envoltura local; carga el modelo únicamente al elegir --reranker cross-encoder."""

    def __init__(self, proyecto: Path, *, nombre: str = MODELO_RERANKER):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                'Falta sentence-transformers en .venv-rag. Instala con: '
                '.venv-rag/bin/python -m pip install sentence-transformers'
            ) from exc
        carpeta = Path(proyecto).expanduser().resolve() / 'Backend' / '.cache_reranker'
        carpeta.mkdir(parents=True, exist_ok=True)
        self.modelo = CrossEncoder(nombre, cache_folder=str(carpeta), max_length=512)

    def predict(self, pares: list[tuple[str, str]]) -> Any:
        return self.modelo.predict(pares, batch_size=8, show_progress_bar=False)


def ReordenarCandidatos(consulta: str, hallazgos: list[dict], *, reranker: Any) -> list[dict]:
    """Orden estable sin inventar fuentes, truncar su contenido ni cambiar el ámbito."""
    if not isinstance(consulta, str) or not consulta.strip():
        raise ValueError('Consulta inválida para reranking')
    if not isinstance(hallazgos, list) or any(
        not isinstance(h, dict) or not isinstance(h.get('id'), str)
        or not isinstance(h.get('texto'), str) for h in hallazgos
    ):
        raise ValueError('Candidatos inválidos para reranking')
    if len({h['id'] for h in hallazgos}) != len(hallazgos):
        raise ValueError('IDs duplicados para reranking')
    if not hallazgos:
        return []
    if not callable(getattr(reranker, 'predict', None)):
        raise ValueError('Reranker inválido')
    pares = [(consulta, h['texto']) for h in hallazgos]
    scores = list(reranker.predict(pares))
    if len(scores) != len(hallazgos):
        raise ValueError('Número de puntuaciones de reranker incorrecto')
    valores = []
    for valor in scores:
        try:
            numero = float(valor)
        except (TypeError, ValueError) as exc:
            raise ValueError('Puntuación de reranker inválida') from exc
        if not math.isfinite(numero):
            raise ValueError('Puntuación de reranker no finita')
        valores.append(numero)
    orden = sorted(range(len(hallazgos)), key=lambda i: (-valores[i], i))
    return [{**hallazgos[i], 'puntaje_rerank': valores[i]} for i in orden]
