"""Índice RAG ChromaDB persistente local, sin nube ni Groq.

Desde Backend/:
  python -m app.Recuperacion.IndiceChromaLocal --proyecto .. --solo-validar
  python -m app.Recuperacion.IndiceChromaLocal --proyecto ..

Un cambio de corpus o modelo exige --reconstruir (BORRA la colección anterior).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from app.Procesamiento.AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
from .EmbeddingsLocales import EmbeddingsLocales, MODELO_INICIAL

BACKEND = Path(__file__).resolve().parents[2]
COLECCION = 'wh40k_rag_documentos_v1'
RESERVA_INDICE = 300_000_000


def LeerVista(ruta: str | Path) -> dict:
    vista = json.loads(Path(ruta).read_text(encoding='utf-8'))
    ValidarVista(vista)
    return vista


def ValidarVista(vista: dict) -> None:
    if not isinstance(vista, dict) or vista.get('Esquema') != 'wh40k.vista.recuperacion.v1' or not isinstance(vista.get('Chunks'), list):
        raise ValueError('Se requiere una VistaRecuperacionRAG v1')
    if not vista['Chunks']:
        raise ValueError('Vista vacía')
    ids = set()
    for c in vista['Chunks']:
        if not isinstance(c, dict) or not isinstance(c.get('id'), str) or not c['id'] or c['id'] in ids:
            raise ValueError('IDs duplicados o incompletos')
        ids.add(c['id'])
        if (not isinstance(c.get('texto_embedding'), str) or not c['texto_embedding'].strip()
                or not isinstance(c.get('texto_original_limpio'), str) or not c['texto_original_limpio'].strip()):
            raise ValueError('Chunk sin contenido recuperable')
        m = c.get('metadata')
        if not isinstance(m, dict) or not isinstance(m.get('documento'), str) or not m['documento'] or type(m.get('pagina')) is not int or m['pagina'] < 1:
            raise ValueError('Metadata de fuente inválida')
        if type(m.get('seleccion_predeterminada')) is not bool:
            raise ValueError('Falta la restricción explícita de ámbito')


def HuellaVista(vista: dict) -> str:
    ValidarVista(vista)
    material = [(c['id'], c['texto_embedding'], c['metadata']) for c in vista['Chunks']]
    return sha256(json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _metadata(c: dict) -> dict:
    m = c['metadata']
    return {
        'documento': m['documento'], 'pagina': m['pagina'],
        'tipo_documento': str(m.get('tipo_documento') or 'desconocido'),
        'ambito': str(m.get('ambito') or 'desconocido'),
        'tipo_chunk': str(m.get('tipo_chunk') or 'texto_general'),
        'seccion': str(m.get('seccion_candidata') or ''),
        'version_candidata': str(m.get('version_candidata') or ''),
        'vigencia_verificada': bool(m.get('vigencia_verificada', False)),
        'seleccion_predeterminada': m['seleccion_predeterminada'],
        'requiere_revision': bool(m.get('requiere_revision', False)),
    }


def _ruta_protegida(proyecto: Path, ruta: Path) -> Path:
    p = ruta.expanduser().resolve()
    if not p.is_relative_to(proyecto):
        raise ValueError('El índice debe guardarse dentro del proyecto de 5 GB')
    return p


def _cliente_local(ruta: Path):
    try:
        import chromadb
    except ImportError as e:
        raise RuntimeError('Falta ChromaDB: python -m pip install chromadb') from e
    return chromadb.PersistentClient(path=str(ruta))


def _coleccion(cliente: Any, nombre: str, modelo: str, huella: str, reconstruir: bool):
    nombres = [x.name if hasattr(x, 'name') else x for x in cliente.list_collections()]
    if nombre in nombres:
        if reconstruir:
            cliente.delete_collection(name=nombre)
        else:
            existente = cliente.get_collection(name=nombre)
            meta = existente.metadata or {}
            if meta.get('modelo') != modelo or meta.get('huella_vista') != huella:
                raise ValueError('Índice pertenece a otro corpus/modelo. Usa --reconstruir solo si deseas reemplazarlo')
            return existente
    return cliente.create_collection(name=nombre, metadata={
        'modelo': modelo, 'huella_vista': huella, 'esquema': 'wh40k.indice.chroma.v1', 'estado': 'en_proceso'
    })


def IndexarVista(vista: dict, *, proyecto: str | Path, embeddings: Any,
                 cliente: Any = None, nombre_coleccion: str = COLECCION,
                 lote: int = 32, reconstruir: bool = False,
                 limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict:
    """Batches idempotentes, fuente íntegra, sin embeddings de Chroma por defecto."""
    ValidarVista(vista)
    raiz = Path(proyecto).expanduser().resolve()
    if not raiz.is_dir():
        raise ValueError('Proyecto inexistente')
    if type(lote) is not int or not 1 <= lote <= 256:
        raise ValueError('lote fuera de 1..256')
    ruta_indice = _ruta_protegida(raiz, raiz / 'Backend' / '.chroma_rag')
    ComprobarPresupuesto(raiz, reserva_bytes=RESERVA_INDICE, limite_bytes=limite_bytes)
    if cliente is None:
        ruta_indice.mkdir(parents=True, exist_ok=True)
        cliente = _cliente_local(ruta_indice)
    huella = HuellaVista(vista)
    col = _coleccion(cliente, nombre_coleccion, embeddings.nombre, huella, reconstruir)
    chunks = list(vista['Chunks'])
    if col.count() == len(chunks) and (col.metadata or {}).get('estado') == 'listo':
        return {'Total': len(chunks), 'Insertados': 0, 'Existentes': col.count(), 'Reutilizado': True,
                'Modelo': embeddings.nombre, 'HuellaVista': huella, 'Coleccion': nombre_coleccion}
    # Reintentar de forma idempotente después de interrupción con upsert.
    col.modify(metadata={'modelo': embeddings.nombre, 'huella_vista': huella,
                         'esquema': 'wh40k.indice.chroma.v1', 'estado': 'en_proceso'})
    for i in range(0, len(chunks), lote):
        parte = chunks[i:i+lote]
        vectores = embeddings.codificar([c['texto_embedding'] for c in parte], lote=lote)
        col.upsert(ids=[c['id'] for c in parte], embeddings=vectores,
                   documents=[c['texto_original_limpio'] for c in parte],
                   metadatas=[_metadata(c) for c in parte])
        ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
    if col.count() != len(chunks):
        raise RuntimeError('El índice contiene una cantidad de IDs distinta a la vista')
    col.modify(metadata={'modelo': embeddings.nombre, 'huella_vista': huella,
                         'esquema': 'wh40k.indice.chroma.v1', 'estado': 'listo'})
    return {'Total': len(chunks), 'Insertados': len(chunks), 'Existentes': col.count(), 'Reutilizado': False,
            'Modelo': embeddings.nombre, 'HuellaVista': huella, 'Coleccion': nombre_coleccion}


def BuscarEvidencias(consulta: str, *, embeddings: Any, coleccion: Any,
                     ambito: str = 'predeterminado', k: int = 5) -> list[dict]:
    """Devuelve documento, página, texto y puntuación. Excluye fuentes especiales por defecto."""
    if not isinstance(consulta, str) or not consulta.strip() or ambito not in ('predeterminado', 'explicito') or type(k) is not int or k < 1:
        raise ValueError('Consulta, ámbito o k inválido')
    if (coleccion.metadata or {}).get('modelo') != embeddings.nombre or (coleccion.metadata or {}).get('estado') != 'listo':
        raise ValueError('Colección incompleta o modelo de embeddings distinto')
    if coleccion.count() == 0:
        return []
    vec = embeddings.codificar([consulta])[0]
    args = {'query_embeddings': [vec], 'n_results': min(k, coleccion.count()),
            'include': ['metadatas', 'documents', 'distances']}
    if ambito == 'predeterminado':
        args['where'] = {'seleccion_predeterminada': True}
    res = coleccion.query(**args)
    ids = (res.get('ids') or [[]])[0]
    metas = (res.get('metadatas') or [[]])[0]
    docs = (res.get('documents') or [[]])[0]
    dist = (res.get('distances') or [[]])[0]
    return [{'id': ident, 'metadata': meta, 'texto': doc, 'distancia': float(distance)}
            for ident, meta, doc, distance in zip(ids, metas, docs, dist)]


def main() -> None:
    p = argparse.ArgumentParser(description='Indexación local ChromaDB + Model2Vec, sin Groq')
    p.add_argument('--proyecto', type=Path, default=BACKEND.parent)
    p.add_argument('--vista', type=Path, default=BACKEND / 'preprocesos' / 'VistaRecuperacionRAG.json')
    p.add_argument('--modelo', default=MODELO_INICIAL)
    p.add_argument('--solo-validar', action='store_true')
    p.add_argument('--reconstruir', action='store_true', help='Borra y reemplaza la colección existente; solo con autorización explícita')
    p.add_argument('--limite-gb', type=float, default=5.0)
    p.add_argument('--lote', type=int, default=32)
    a = p.parse_args()
    if not 0 < a.limite_gb <= 5:
        p.error('El límite máximo es 5 GB')
    limite = int(a.limite_gb * 1_000_000_000)
    raiz = a.proyecto.expanduser().resolve()
    vista = LeerVista(a.vista)
    espacio = ComprobarPresupuesto(raiz, reserva_bytes=RESERVA_INDICE, limite_bytes=limite)
    print(f'Corpus: {len(vista["Chunks"])} chunks; documentos: {len({c["metadata"]["documento"] for c in vista["Chunks"]})}')
    print(f'Presupuesto actual: {espacio["TotalBytes"]/1e9:.3f}/5.000 GB; modelo: {a.modelo}')
    if a.solo_validar:
        print('Solo validación: no se descargó modelo ni se escribió en ChromaDB')
        return
    modelo = EmbeddingsLocales(raiz, nombre=a.modelo, limite_bytes=limite)
    res = IndexarVista(vista, proyecto=raiz, embeddings=modelo, lote=a.lote,
                       reconstruir=a.reconstruir, limite_bytes=limite)
    uso = ComprobarPresupuesto(raiz, limite_bytes=limite)
    print(f'Indexados: {res["Existentes"]}; reuso: {res["Reutilizado"]}; índice: Backend/.chroma_rag')
    print(f'Uso total: {uso["TotalBytes"]/1e9:.3f}/5.000 GB')


if __name__ == '__main__':
    main()
