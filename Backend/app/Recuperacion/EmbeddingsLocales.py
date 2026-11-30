"""Embeddings multilingües Model2Vec, CPU y caché CONTADA en el presupuesto de 5 GB.

Modelo inicial: minishlab/blink-multilingual-64M. Es un modelo ESTÁTICO, no
multilingual-e5-small ni un LLM. El benchmark decidirá si sirve para la tarea.
No descarga nada al importar este módulo. Las pruebas admiten un modelo falso.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO

MODELO_INICIAL = 'minishlab/blink-multilingual-64M'
RESERVA_DESCARGA = 800_000_000


def _dentro(raiz: Path, ruta: Path) -> Path:
    raiz = raiz.expanduser().resolve()
    ruta = ruta.expanduser().resolve()
    if not ruta.is_relative_to(raiz):
        raise ValueError('La caché de embeddings debe estar dentro del proyecto de 5 GB')
    return ruta


def ValidarVectores(vectores: Any, cantidad: int, dimension: int | None = None) -> list[list[float]]:
    """No admite NaN, infinitos, vectores nulos o dimensiones distintas."""
    salida = []
    for vector in vectores:
        fila = [float(x) for x in vector]
        if not fila or any(not math.isfinite(x) for x in fila):
            raise ValueError('Vector vacío o con valores no finitos')
        if dimension is None:
            dimension = len(fila)
        if len(fila) != dimension:
            raise ValueError('Embeddings con dimensiones diferentes')
        norma = math.sqrt(sum(v * v for v in fila))
        if norma <= 0:
            raise ValueError('Embedding de norma cero')
        salida.append([x / norma for x in fila])
    if len(salida) != cantidad:
        raise ValueError(f'Cantidad de vectores inesperada: {len(salida)} != {cantidad}')
    return salida


class EmbeddingsLocales:
    """Envoltorio de inyección sencilla; la carga real es explícita."""

    def __init__(self, proyecto: str | Path, *, nombre: str = MODELO_INICIAL,
                 modelo: Any = None, limite_bytes: int = LIMITE_BYTES_DEFECTO):
        self.proyecto = Path(proyecto).expanduser().resolve()
        if not self.proyecto.is_dir() or not nombre or not isinstance(nombre, str):
            raise ValueError('Proyecto o modelo inválidos')
        self.nombre = nombre
        self.limite_bytes = limite_bytes
        self.cache = _dentro(self.proyecto, self.proyecto / 'Backend' / '.cache_rag' / 'huggingface')
        ComprobarPresupuesto(self.proyecto, limite_bytes=limite_bytes)
        if modelo is None:
            # Reserva conservadora antes de descargar. No instala dependencias pesadas.
            ComprobarPresupuesto(self.proyecto, reserva_bytes=RESERVA_DESCARGA,
                                 limite_bytes=limite_bytes)
            self.cache.mkdir(parents=True, exist_ok=True)
            # Hugging Face consulta estas variables al IMPORTAR huggingface_hub.
            # Fijarlas aquí evita descargas fuera del contador del proyecto.
            os.environ['HF_HOME'] = str(self.cache)
            os.environ['HF_HUB_CACHE'] = str(self.cache / 'hub')
            try:
                from model2vec import StaticModel
            except ImportError as e:
                raise RuntimeError('Falta Model2Vec: python -m pip install model2vec') from e
            modelo = StaticModel.from_pretrained(nombre)
            ComprobarPresupuesto(self.proyecto, limite_bytes=limite_bytes)
        self.modelo = modelo
        self.dimension: int | None = None

    def codificar(self, textos: list[str], *, lote: int = 32) -> list[list[float]]:
        if type(lote) is not int or lote < 1:
            raise ValueError('lote debe ser entero positivo')
        if not isinstance(textos, list) or any(not isinstance(t, str) or not t.strip() for t in textos):
            raise ValueError('Todos los textos deben ser no vacíos')
        if not textos:
            return []
        resultado = []
        for i in range(0, len(textos), lote):
            parte = textos[i:i+lote]
            embeddings = ValidarVectores(self.modelo.encode(parte), len(parte), self.dimension)
            if self.dimension is None:
                self.dimension = len(embeddings[0])
            resultado.extend(embeddings)
        return resultado
