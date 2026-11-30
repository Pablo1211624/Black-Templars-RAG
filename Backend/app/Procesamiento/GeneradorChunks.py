"""Generación de chunks semánticos para un RAG documental de Warhammer 40K.

Entrada: ``preprocesos/PdfExtraccionFichasReporte.json`` (lista de fichas).
Salida: ``preprocesos/ChunksSemanticos.json`` y ``preprocesos/AuditoriaChunks.json``.

NO interpreta la legalidad de una unidad ni modifica las reglas de origen.
Los metadatos son escalares, compatibles con la interfaz de ChromaDB:
``collection.add(ids=[...], documents=[...], metadatas=[...])``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

_RAIZ_BACKEND = Path(__file__).resolve().parents[2]
_ENTRADA = _RAIZ_BACKEND / "preprocesos" / "PdfExtraccionFichasReporte.json"
_SALIDA = _RAIZ_BACKEND / "preprocesos" / "ChunksSemanticos.json"
_AUDITORIA = _RAIZ_BACKEND / "preprocesos" / "AuditoriaChunks.json"

# Los perfiles alternativos de un arma se indexan juntos, sin mezclarlos con
# perfiles de armas distintas ni con su versión de cuerpo a cuerpo.
_MODOS_ARMA = {"standard", "supercharge", "strike", "sweep", "frag", "krak", "coup de grace"}
_PATRON_NOTA = re.compile(r"(?<!\*)\*{1,3}(?!\*)")
_SECCIONES = (
    ("Habilidades", "habilidades", "Habilidades"),
    ("HabilidadesEquipo", "habilidades_equipo", "Habilidades de equipamiento"),
    ("Composicion", "composicion", "Composición de la unidad"),
    ("ReglasDanio", "reglas_danio", "Reglas por daño"),
)


def _faccion_documento(documento: str) -> str:
    nombre = documento.lower().replace("-", "_")
    if "black_templars" in nombre:
        return "Black Templars"
    if "space_marines" in nombre:
        return "Space Marines"
    return "No especificada"


def _paginas(paginas: Any) -> list[int]:
    if not isinstance(paginas, list):
        return []
    return sorted({p for p in paginas if type(p) is int and p > 0})


def _referencias(ficha: dict[str, Any]) -> list[int]:
    return _paginas([p.get("Pagina") for p in ficha.get("Paginas", []) if isinstance(p, dict)])


def _marcadores(texto: str) -> set[str]:
    return set(_PATRON_NOTA.findall(texto))


def _estado_interpretacion(ficha: dict[str, Any], regla: str) -> str:
    rutas = (("InterpretacionOpciones", "Estructuradas"),
             ("InterpretacionRestricciones", "Interpretadas"),
             ("InterpretacionCompuestas", "Compuestas"))
    for contenedor, campo in rutas:
        for x in ficha.get(contenedor, {}).get(campo, []):
            if isinstance(x, dict) and x.get("ReglaOriginal") == regla:
                return "Interpretada"
    return "Pendiente"


def _nombre_base_arma(nombre: str) -> str:
    # Solo el sufijo (tras raya espaciada) indica un perfil alternativo.
    partes = re.split(r"\s+[–—-]\s+", nombre.strip())
    if len(partes) == 2 and partes[1].strip().casefold() in _MODOS_ARMA:
        return partes[0].strip()
    return nombre.strip()


def _crear(
    ficha: dict[str, Any], tipo: str, indice: str | int, contenido: str,
    *, pagina: int | None = None, paginas: list[int] | None = None,
    respaldo: bool = False, revision: bool = False,
    control: dict[str, Any] | None = None,
    extras: dict[str, str | int | float | bool] | None = None,
) -> dict[str, Any]:
    documento = ficha["Documento"]
    unidad = ficha["Unidad"]
    if not isinstance(contenido, str) or not contenido.strip():
        raise ValueError("No se permiten chunks sin contenido")
    claves = (documento, unidad, tipo, str(indice), contenido)
    identificador = "wh40k_" + sha256("\x1f".join(claves).encode("utf-8")).hexdigest()[:24]
    paginas_fuente = _paginas((paginas or []) + ([pagina] if pagina is not None else []))
    metadata: dict[str, str | int | float | bool] = {
        "documento": documento,
        "unidad": unidad,
        "faccion_documento": _faccion_documento(documento),
        "seccion": tipo,
        "paginas": ",".join(str(p) for p in paginas_fuente),
        "es_legends": ficha.get("EsLegends") is True,
        "es_respaldo": respaldo,
        "requiere_revision": revision,
    }
    if pagina is not None:
        metadata["pagina"] = pagina
    if extras:
        metadata.update(extras)
    return {"id": identificador, "contenido": contenido, "metadata": metadata,
            "control": deepcopy(control) if control else {}}


def GenerarChunks(
    Fichas: list[dict[str, Any]], *, incluir_respaldo: bool = True,
    max_caracteres_recomendado: int = 2400,
) -> list[dict[str, Any]]:
    """Genera chunks preservando reglas completas, alternativas y notas vinculadas.

    Los chunks no se cortan arbitrariamente: si exceden el tamaño recomendado
    se marcan para revisión en lugar de separar una regla de su contexto.
    Las páginas de respaldo se distinguen de los chunks principales; se pueden
    filtrar al indexar por ``metadata['es_respaldo']``.
    """
    if not isinstance(Fichas, list) or not Fichas:
        raise ValueError("Se esperaba una lista no vacía de fichas extraídas")
    if type(max_caracteres_recomendado) is not int or max_caracteres_recomendado < 100:
        raise ValueError("max_caracteres_recomendado debe ser un entero >= 100")

    chunks: list[dict[str, Any]] = []
    fuentes: set[tuple[str, str]] = set()

    def agregar(chunk: dict[str, Any]) -> None:
        if len(chunk["contenido"]) > max_caracteres_recomendado:
            chunk["metadata"]["requiere_revision"] = True
            chunk["control"].setdefault("advertencias", []).append("ChunkExtensoSinCortar")
        chunks.append(chunk)

    for ficha in Fichas:
        if not isinstance(ficha, dict):
            raise ValueError("Una ficha no es un objeto JSON")
        unidad, documento = ficha.get("Unidad"), ficha.get("Documento")
        if not isinstance(unidad, str) or not unidad.strip():
            raise ValueError("Hay una ficha sin nombre de unidad")
        if not isinstance(documento, str) or not documento.strip():
            raise ValueError(f"La unidad {unidad} no tiene documento de origen")
        clave_fuente = (documento, unidad)
        if clave_fuente in fuentes:
            raise ValueError(f"Ficha duplicada para unidad y documento: {unidad}")
        fuentes.add(clave_fuente)
        ref_paginas = _referencias(ficha)

        # Estadísticas: la extracción no registra página en cada fila.
        # Por tanto NO afirmamos una página exacta y usamos el rango de la ficha.
        caracteristicas = ficha.get("Caracteristicas", [])
        if caracteristicas:
            lineas = [f"Unidad: {unidad}", "Sección: Características"]
            for n, fila in enumerate(caracteristicas, start=1):
                valores = [f"{k}: {fila[k]}" for k in ("M", "T", "SV", "W", "LD", "OC")
                           if k in fila]
                modelos = fila.get("Modelos") or []
                if modelos:
                    valores.append("Modelos: " + ", ".join(str(x) for x in modelos))
                lineas.append(f"Perfil {n}: " + "; ".join(valores))
            agregar(_crear(ficha, "caracteristicas", 0, "\n".join(lineas),
                           paginas=ref_paginas,
                           control={"filas": len(caracteristicas), "pagina_exacta_disponible": False}))

        # Cada declaración de equipo puede corresponder a un sujeto diferente.
        for i, declaracion in enumerate(ficha.get("EquipamientoInicial", [])):
            elementos = declaracion.get("Elementos", [])
            lineas = [f"Unidad: {unidad}", "Sección: Equipamiento inicial",
                      f"Sujeto: {declaracion.get('Sujeto', 'No indicado')}"]
            if declaracion.get("TextoFuente"):
                lineas.append("Texto original: " + declaracion["TextoFuente"])
            elif elementos:
                lineas.append("Equipo extraído: " + "; ".join(
                    f"{e.get('Cantidad', 1)} {e.get('Nombre', '')}" for e in elementos))
            else:
                continue
            agregar(_crear(ficha, "equipamiento_inicial", i, "\n".join(lineas),
                           pagina=declaracion.get("Pagina"),
                           control={"indice_declaracion": i, "sujeto": declaracion.get("Sujeto"), "elementos": elementos}))

        # Una habilidad completa o sección de composición no se fragmenta por longitud.
        for clave, tipo, titulo in _SECCIONES:
            for i, seccion in enumerate(ficha.get("Secciones", {}).get(clave, [])):
                texto = seccion.get("Texto", "")
                if not texto.strip():
                    continue
                agregar(_crear(ficha, tipo, i,
                               f"Unidad: {unidad}\nSección: {titulo}\n{texto}",
                               pagina=seccion.get("Pagina"),
                               control={"indice_seccion": i, "encabezado_original": seccion.get("Encabezado")}))

        # Un mismo arma con perfiles alternativos ('standard'/'supercharge', etc.)
        # queda unida en un único chunk. No se fusiona entre disparo y melé.
        for categoria, tipo in (("Disparo", "arma_disparo"), ("CuerpoACuerpo", "arma_cuerpo_a_cuerpo")):
            grupos: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
            for i, perfil in enumerate(ficha.get("Armas", {}).get(categoria, [])):
                if perfil.get("Nombre"):
                    grupos[_nombre_base_arma(perfil["Nombre"]).casefold()].append((i, perfil))
            for nombre, grupo in grupos.items():
                nombres = [p.get("Nombre", "") for _, p in grupo]
                lineas = [f"Unidad: {unidad}",
                          "Sección: Armas de disparo" if categoria == "Disparo" else "Sección: Armas cuerpo a cuerpo"]
                for _, perfil in grupo:
                    campos = [f"{k}: {perfil[k]}" for k in ("Rango", "A", "BS", "WS", "S", "AP", "D")
                              if k in perfil]
                    habilidades = perfil.get("Habilidades", [])
                    if habilidades:
                        campos.append("Habilidades: " + ", ".join(habilidades))
                    lineas.append(f"Arma: {perfil['Nombre']}\n" + "; ".join(campos))
                paginas_grupo = _paginas([perfil.get("Pagina") for _, perfil in grupo])
                agregar(_crear(ficha, tipo, grupo[0][0], "\n".join(lineas),
                               pagina=paginas_grupo[0] if len(paginas_grupo) == 1 else None,
                               paginas=paginas_grupo,
                               control={"nombres_perfiles": nombres,
                                        "indices_perfiles": [idx for idx, _ in grupo],
                                        "cantidad_perfiles": len(grupo)},
                               extras={"nombre_arma": _nombre_base_arma(nombres[0])}))

        # REGLAS ORIGINALES: nunca sustituir por una interpretación del parser.
        # Se conserva íntegro el encabezado, sus alternativas y notas asteriscadas.
        opciones = ficha.get("OpcionesEquipo", {})
        notas = opciones.get("Notas", [])
        notas_utilizadas: set[int] = set()
        for i, regla in enumerate(opciones.get("Reglas", [])):
            texto_regla = regla.get("Regla", "")
            if not texto_regla.strip():
                raise ValueError(f"Regla vacía en {unidad}, índice {i}")
            alternativas = regla.get("Alternativas", []) or []
            pagina = regla.get("Pagina")
            referencias = set().union(*[_marcadores(x) for x in [texto_regla, *alternativas]])
            vinculadas: list[dict[str, Any]] = []
            for j, nota in enumerate(notas):
                if nota.get("Marcador") in referencias and nota.get("Pagina") == pagina:
                    vinculadas.append(nota)
                    notas_utilizadas.add(j)
            faltantes = sorted(referencias - {nota.get("Marcador") for nota in vinculadas})
            estado = _estado_interpretacion(ficha, texto_regla)
            lineas = [f"Unidad: {unidad}", "Sección: Opciones de equipamiento",
                      "Regla original: " + texto_regla]
            if alternativas:
                lineas.append("Alternativas de esta regla:")
                lineas.extend(f"- {x}" for x in alternativas)
            for nota in vinculadas:
                lineas.append(f"Nota {nota['Marcador']}: {nota.get('Texto', '')}")
            agregar(_crear(ficha, "opciones_equipo", i, "\n".join(lineas),
                           pagina=pagina, revision=bool(faltantes or estado == "Pendiente"),
                           control={"indice_regla": i, "regla_original": texto_regla,
                                    "alternativas_originales": alternativas,
                                    "notas_vinculadas": vinculadas,
                                    "marcadores_sin_nota": faltantes,
                                    "estado_interpretacion": estado},
                           extras={"indice_regla": i, "estado_interpretacion": estado}))

        # Una nota extraída sin vínculo seguro también debe conservarse.
        for j, nota in enumerate(notas):
            if j not in notas_utilizadas:
                agregar(_crear(ficha, "nota_equipo_sin_vinculo", j,
                               f"Unidad: {unidad}\nSección: Nota de equipamiento no vinculada\n"
                               f"Marcador: {nota.get('Marcador', '')}\nTexto: {nota.get('Texto', '')}",
                               pagina=nota.get("Pagina"), revision=True,
                               control={"nota_original": nota, "motivo": "SinReglaVinculada"}))

        # Evita perder reglas no representadas aún en las secciones extraídas:
        # LEADER, TRANSPORT, keywords, lore y texto de las páginas oficiales.
        # Se separa como respaldo para poder indexar y buscar con estrategia propia.
        if incluir_respaldo:
            for i, pagina in enumerate(ficha.get("Paginas", [])):
                texto = pagina.get("Texto", "")
                if texto.strip():
                    agregar(_crear(ficha, "pagina_respaldo", i,
                                   f"Unidad: {unidad}\nTexto original de la página {pagina.get('Pagina')}:\n{texto}",
                                   pagina=pagina.get("Pagina"), respaldo=True,
                                   control={"indice_pagina": i, "texto_original": texto,
                                            "origen": "Paginas.Texto", "posible_duplicacion": True}))

    identificadores = [c["id"] for c in chunks]
    if len(identificadores) != len(set(identificadores)):
        raise ValueError("Se detectaron identificadores de chunks duplicados")
    return chunks


def AuditarChunks(Fichas: list[dict[str, Any]], Chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Audita correspondencia entre la extracción y los chunks generados.

    Es una prueba de *integridad de datos*, no una evaluación de recuperación
    de información ni una validación de reglas de Warhammer.
    """
    reglas_origen = [
        (f["Documento"], f["Unidad"], i, r.get("Regla", ""),
         tuple(r.get("Alternativas", []) or []))
        for f in Fichas for i, r in enumerate(f.get("OpcionesEquipo", {}).get("Reglas", []))
    ]
    reglas_chunks = [
        (c["metadata"]["documento"], c["metadata"]["unidad"],
         c["control"].get("indice_regla"), c["control"].get("regla_original"),
         tuple(c["control"].get("alternativas_originales", [])))
        for c in Chunks if c["metadata"]["seccion"] == "opciones_equipo"
    ]
    perfiles_origen = [
        (f["Documento"], f["Unidad"], categoria, i, perfil.get("Nombre"))
        for f in Fichas for categoria in ("Disparo", "CuerpoACuerpo")
        for i, perfil in enumerate(f.get("Armas", {}).get(categoria, []))
        if perfil.get("Nombre")
    ]
    perfiles_chunks = [
        (c["metadata"]["documento"], c["metadata"]["unidad"],
         "Disparo" if c["metadata"]["seccion"] == "arma_disparo" else "CuerpoACuerpo",
         indice, nombre)
        for c in Chunks if c["metadata"]["seccion"] in ("arma_disparo", "arma_cuerpo_a_cuerpo")
        for indice, nombre in zip(c["control"].get("indices_perfiles", []),
                                  c["control"].get("nombres_perfiles", []))
    ]
    paginas_origen = [
        (f["Documento"], f["Unidad"], i, p.get("Pagina"), p.get("Texto", ""))
        for f in Fichas for i, p in enumerate(f.get("Paginas", [])) if p.get("Texto", "").strip()
    ]
    paginas_chunks = [
        (c["metadata"]["documento"], c["metadata"]["unidad"],
         c["control"].get("indice_pagina"), c["metadata"].get("pagina"),
         c["control"].get("texto_original"))
        for c in Chunks if c["metadata"]["seccion"] == "pagina_respaldo"
    ]
    secciones_origen = Counter(
        (f["Documento"], f["Unidad"], tipo, i)
        for f in Fichas for clave, tipo, _ in _SECCIONES
        for i, s in enumerate(f.get("Secciones", {}).get(clave, [])) if s.get("Texto", "").strip()
    )
    secciones_chunks = Counter(
        (c["metadata"]["documento"], c["metadata"]["unidad"],
         c["metadata"]["seccion"], c["control"].get("indice_seccion"))
        for c in Chunks if c["metadata"]["seccion"] in {x[1] for x in _SECCIONES}
    )
    equipo_origen = Counter(
        (f["Documento"], f["Unidad"], i)
        for f in Fichas for i, d in enumerate(f.get("EquipamientoInicial", []))
        if d.get("TextoFuente") or d.get("Elementos")
    )
    equipo_chunks = Counter(
        (c["metadata"]["documento"], c["metadata"]["unidad"],
         c["control"].get("indice_declaracion"))
        for c in Chunks if c["metadata"]["seccion"] == "equipamiento_inicial"
    )
    stats_origen = sum(bool(f.get("Caracteristicas")) for f in Fichas)
    stats_chunks = sum(c["metadata"]["seccion"] == "caracteristicas" for c in Chunks)
    opciones = [c for c in Chunks if c["metadata"]["seccion"] == "opciones_equipo"]
    respaldo = [c for c in Chunks if c["metadata"]["seccion"] == "pagina_respaldo"]
    pendientes = [c for c in opciones if c["control"].get("estado_interpretacion") == "Pendiente"]
    sin_nota = [c for c in opciones if c["control"].get("marcadores_sin_nota")]
    ids = [c["id"] for c in Chunks]
    tipos = dict(sorted(Counter(c["metadata"]["seccion"] for c in Chunks).items()))
    problemas = []
    if Counter(reglas_chunks) != Counter(reglas_origen):
        problemas.append("ReglasOAlternativasNoCoinciden")
    if Counter(perfiles_chunks) != Counter(perfiles_origen):
        problemas.append("PerfilesDeArmasNoCoinciden")
    if respaldo and Counter(paginas_chunks) != Counter(paginas_origen):
        problemas.append("PaginasDeRespaldoIncompletas")
    if secciones_origen != secciones_chunks:
        problemas.append("SeccionesNoCoinciden")
    if equipo_origen != equipo_chunks:
        problemas.append("EquipamientoInicialNoCoincide")
    if stats_origen != stats_chunks:
        problemas.append("CaracteristicasNoCoinciden")
    if len(ids) != len(set(ids)):
        problemas.append("IDsDuplicados")
    if any(not c["contenido"].strip() for c in Chunks):
        problemas.append("ChunksVacios")
    if any(not all(type(v) in (str, int, float, bool) for v in c["metadata"].values())
           for c in Chunks):
        problemas.append("MetadataNoEscalar")
    return {
        "Resumen": {
            "Fichas": len(Fichas), "Chunks": len(Chunks),
            "ChunksPrincipales": len(Chunks) - len(respaldo),
            "ChunksRespaldo": len(respaldo),
            "ReglasOriginales": len(reglas_origen), "ReglasEnChunks": len(reglas_chunks),
            "PerfilesArmaOriginales": len(perfiles_origen), "PerfilesArmaEnChunks": len(perfiles_chunks),
            "PaginasOriginales": len(paginas_origen),
            "SeccionesOriginales": sum(secciones_origen.values()),
            "SeccionesEnChunks": sum(secciones_chunks.values()),
            "DeclaracionesEquipoOriginales": sum(equipo_origen.values()),
            "DeclaracionesEquipoEnChunks": sum(equipo_chunks.values()),
            "FichasConCaracteristicas": stats_origen,
            "ChunksCaracteristicas": stats_chunks,
            "ReglasPendientesDeInterpretacion": len(pendientes),
            "ReglasConMarcadoresSinNota": len(sin_nota),
            "ChunksMarcadosParaRevision": sum(c["metadata"]["requiere_revision"] for c in Chunks),
            "PorTipo": tipos,
            "IntegridadEstructurada": not problemas,
            "EvaluacionRecuperacionRAG": "Pendiente: aún no hay embeddings ni consultas",
            "CertificaLegalidad": False,
        },
        "ProblemasIntegridad": problemas,
        "ReglasPendientes": [{"Unidad": c["metadata"]["unidad"],
                              "Pagina": c["metadata"].get("pagina"),
                              "ReglaOriginal": c["control"]["regla_original"]}
                             for c in pendientes],
        "MarcadoresSinNota": [{"Unidad": c["metadata"]["unidad"],
                               "Pagina": c["metadata"].get("pagina"),
                               "Marcadores": c["control"]["marcadores_sin_nota"]}
                              for c in sin_nota],
        "Alcance": (
            "Auditoría de integridad de chunks a partir del JSON extraído. "
            "No comprueba cobertura semántica total de los PDF, calidad de embeddings, "
            "recall/precision de búsqueda ni legalidad de configuraciones. "
            "Las páginas de respaldo pueden repetir texto de chunks principales."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generar chunks semánticos para RAG WH40K")
    parser.add_argument("--entrada", type=Path, default=_ENTRADA)
    parser.add_argument("--salida", type=Path, default=_SALIDA)
    parser.add_argument("--auditoria", type=Path, default=_AUDITORIA)
    parser.add_argument("--sin-respaldo", action="store_true",
                        help="No incluir chunks con el texto original de cada página")
    args = parser.parse_args(argv)
    if not args.entrada.is_file():
        parser.error(f"No se encontró {args.entrada}; primero ejecuta la extracción de fichas")
    fichas = json.loads(args.entrada.read_text(encoding="utf-8"))
    chunks = GenerarChunks(fichas, incluir_respaldo=not args.sin_respaldo)
    auditoria = AuditarChunks(fichas, chunks)
    for ruta, datos in ((args.salida, chunks), (args.auditoria, auditoria)):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    resumen = auditoria["Resumen"]
    print(f"Fichas: {resumen['Fichas']}")
    print(f"Chunks principales: {resumen['ChunksPrincipales']}")
    print(f"Chunks de respaldo: {resumen['ChunksRespaldo']}")
    print(f"Reglas preservadas: {resumen['ReglasEnChunks']} / {resumen['ReglasOriginales']}")
    print(f"Perfiles preservados: {resumen['PerfilesArmaEnChunks']} / {resumen['PerfilesArmaOriginales']}")
    print(f"Reglas pendientes de interpretación: {resumen['ReglasPendientesDeInterpretacion']}")
    print(f"Integridad estructurada: {resumen['IntegridadEstructurada']}")
    print(f"Salida: {args.salida}")
    print(f"Auditoría: {args.auditoria}")
    return 0 if resumen["IntegridadEstructurada"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
