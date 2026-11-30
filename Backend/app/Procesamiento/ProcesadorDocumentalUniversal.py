"""Extracción documental independiente del formato para el RAG WH40K.

Etapa exclusivamente documental: PDF -> bloques + geometría + metadatos -> JSON.
No genera chunks, embeddings, partidas, reglas simuladas ni usa Groq.

No depende de una lista de nombres ni omite las primeras páginas. Funciona con
fichas, capítulos, FAQ, erratas/fallos, tablas de puntos y documentos futuros.
La ubicación geométrica y los textos crudos se guardan para que la SIGUIENTE
etapa determine los límites semánticos sin perder información.

Desde Backend/:
    python -m app.Procesamiento.ProcesadorDocumentalUniversal --directorio documents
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
from typing import Any, Iterable

import fitz

try:
    from .AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO
except ImportError:  # permite ejecución independiente para pruebas y herramientas
    from AuditorAlmacenamientoRAG import ComprobarPresupuesto, LIMITE_BYTES_DEFECTO

BACKEND = Path(__file__).resolve().parents[2]
DIRECTORIO_PDF = BACKEND / "documents"
SALIDA = BACKEND / "preprocesos" / "DocumentosProcesados.json"
AUDITORIA = BACKEND / "preprocesos" / "AuditoriaDocumental.json"
LIMITE = LIMITE_BYTES_DEFECTO

# Reglas de identificación genéricas, basadas en contenido y no en rutas fijas.
_PATRONES_TIPO = (
    ("actualizacion", re.compile(r"\b(universal rules updates?|rules updates?|balance dataslate|faq|errata)\b", re.I)),
    ("puntos", re.compile(r"\b(munitorum field manual|points values?|points costs?)\b", re.I)),
    ("campeonato", re.compile(r"\b(world championships?|championship rules updates?)\b", re.I)),
    ("evento", re.compile(r"\b(event companion|tournament companion|mission pack)\b", re.I)),
    ("faccion", re.compile(r"\b(faction pack|datasheets|detachment rules)\b", re.I)),
    ("reglas_generales", re.compile(r"\b(core rules|basic rules)\b", re.I)),
)
_PATRON_VERSION = re.compile(r"\b(?:version|v\.)\s*([0-9]+(?:\.[0-9]+){0,3})\b", re.I)
_PATRON_CAMPOS = re.compile(r"^\s*(WHEN|TARGET|EFFECT|RESTRICTIONS?|NOTE)\s*:", re.I)
_PATRON_PREGUNTA = re.compile(r"^\s*(?:Q|QUESTION)\s*[:.]\s*", re.I)
_PATRON_RESPUESTA = re.compile(r"^\s*(?:A|ANSWER)\s*[:.]\s*", re.I)
_PATRON_BULLET = re.compile(r"^\s*[▪■•●◦➤▶\-–] ?")
_PATRON_NIVEL = re.compile(r"^\s*\d{1,3}(?:\.\d{1,3}){1,4}\s+\S")


def _sha256_pdf(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def _limpiar_para_busqueda(texto: str) -> str:
    # Normalización no destructiva: fuente original conservada en TextoPDF.
    texto = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", texto or "")
    return "\n".join(re.sub(r"[ \t]+", " ", linea).strip()
                     for linea in texto.splitlines()).strip()


def _extraer_bloques(pagina: fitz.Page) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recupera texto, fuente y bounding box, sin corregir ni suponer semántica."""
    estructura = pagina.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
    bloques: list[dict[str, Any]] = []
    for indice, b in enumerate(estructura.get("blocks", [])):
        if b.get("type") != 0:
            continue
        lineas = []
        fuentes = []
        tamaños = []
        negrita = False
        for l in b.get("lines", []):
            partes = []
            for s in l.get("spans", []):
                t = s.get("text", "")
                if not t:
                    continue
                partes.append(t)
                f = s.get("font", "")
                fuentes.append(f)
                tamaños.append(float(s.get("size", 0.0)))
                negrita |= "bold" in f.casefold() or bool(int(s.get("flags", 0)) & 16)
            if partes:
                lineas.append("".join(partes))
        texto = "\n".join(lineas)
        if not texto.strip():
            continue
        limpio = _limpiar_para_busqueda(texto)
        primer = limpio.split("\n", 1)[0].strip()
        if _PATRON_CAMPOS.match(primer):
            tipo = "campo_regla"
        elif _PATRON_PREGUNTA.match(primer):
            tipo = "pregunta"
        elif _PATRON_RESPUESTA.match(primer):
            tipo = "respuesta"
        elif _PATRON_BULLET.match(primer):
            tipo = "lista"
        elif _PATRON_NIVEL.match(primer) and len(primer) < 120:
            tipo = "encabezado_candidato"
        elif len(limpio) < 125 and (negrita or (primer.isupper() and len(primer) >= 5)):
            tipo = "encabezado_candidato"
        else:
            tipo = "texto"
        bbox = list(b.get("bbox", (0, 0, 0, 0)))
        bloques.append({
            "IndicePDF": indice,
            "TipoCandidato": tipo,
            "Texto": limpio,
            "BBox": [round(float(v), 2) for v in bbox],
            "TamanoFuenteMax": round(max(tamaños), 2) if tamaños else None,
            "Negrita": negrita,
        })
    # Orden geométrico sugerido, separado del orden original (nunca se pierde).
    orden_yx = sorted(range(len(bloques)), key=lambda i: (
        round(bloques[i]["BBox"][1] / 4), bloques[i]["BBox"][0], bloques[i]["IndicePDF"]))
    ancho = float(pagina.rect.width)
    izquierda = [b for b in bloques if b["BBox"][2] <= ancho * .56 and
                 (b["BBox"][2] - b["BBox"][0]) > ancho * .12]
    derecha = [b for b in bloques if b["BBox"][0] >= ancho * .45 and
               (b["BBox"][2] - b["BBox"][0]) > ancho * .12]
    dos_columnas = len(izquierda) >= 3 and len(derecha) >= 3
    for b in bloques:
        if b["BBox"][2] <= ancho * .56:
            b["ZonaPagina"] = "izquierda"
        elif b["BBox"][0] >= ancho * .45:
            b["ZonaPagina"] = "derecha"
        else:
            b["ZonaPagina"] = "ancho_completo_o_central"
    diagnostico = {"PosibleDobleColumna": dos_columnas,
                   "OrdenGeometricoIndicesPDF": [bloques[i]["IndicePDF"] for i in orden_yx],
                   "AdvertenciaLectura": "La geometría no garantiza el orden semántico, sobre todo en tablas y columnas"
                   if dos_columnas else None}
    return bloques, diagnostico


def _clasificar(textos_iniciales: str) -> tuple[str, str]:
    """Clasifica con el título/introducción de la PRIMERA página, no con referencias internas.

    Un Faction Pack menciona valores de puntos y un manual de reglas menciona
    campeonatos, así que buscar en todo el documento daba falsos positivos.
    Si no es reconocible, el pipeline sigue funcionando como documento genérico.
    """
    cabecera = " ".join(textos_iniciales[:500].split()).casefold()
    inicio = " ".join(textos_iniciales[:1400].split()).casefold()
    reglas = (
        ("campeonato", r"^world championships?\b"),
        ("actualizacion", r"^universal rules updates?\b"),
        ("puntos", r"^munitorum field manual\b"),
        ("faccion", r"^.{0,85}\bfaction pack\s*:\s*version\b"),
        ("reglas_generales", r"^core rules\b"),
        ("evento", r"\bwelcome to the warhammer event companion\b"),
    )
    for tipo, patron in reglas:
        if re.search(patron, cabecera if tipo != "evento" else inicio):
            return tipo, "titulo_o_introduccion"
    # Alternativa genérica: patrones como título exacto cerca del principio,
    # no menciones dispersas de otras clases de documentos.
    for tipo, patron in _PATRONES_TIPO:
        m = patron.search(cabecera[:160])
        if m and m.start() < 45:
            return tipo, "cabecera_candidata"
    return "general_no_clasificado", "sin_clasificacion_confiable"

def _version(texto: str) -> str | None:
    m = _PATRON_VERSION.search(texto[:5000])
    return m.group(1) if m else None


def DescubrirPDF(directorio: str | Path) -> list[Path]:
    directorio = Path(directorio).expanduser().resolve()
    if not directorio.is_dir():
        raise FileNotFoundError(f"Directorio de PDF inexistente: {directorio}")
    rutas = sorted(p for p in directorio.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not rutas:
        raise ValueError(f"No se encontraron archivos PDF en {directorio}")
    return rutas


def ProcesarPDF(ruta: str | Path, *, carpeta_base: str | Path | None = None) -> dict[str, Any]:
    """Procesa cualquier PDF con texto; informa páginas visuales sin OCR."""
    ruta = Path(ruta).expanduser().resolve()
    if not ruta.is_file() or ruta.suffix.lower() != ".pdf":
        raise ValueError(f"No es un PDF existente: {ruta}")
    etiqueta_ruta = str(ruta.relative_to(Path(carpeta_base).resolve())) if carpeta_base and ruta.is_relative_to(Path(carpeta_base).resolve()) else ruta.name
    sha = _sha256_pdf(ruta)
    paginas = []
    encabezado_muestra: list[str] = []
    imagenes = 0
    with fitz.open(ruta) as doc:
        if doc.needs_pass:
            raise ValueError(f"PDF cifrado: {etiqueta_ruta}")
        metadatos_pdf = doc.metadata or {}
        for idx, pagina in enumerate(doc):
            texto_crudo = pagina.get_text("text", sort=False)
            bloques, lectura = _extraer_bloques(pagina)
            if idx < 4:
                encabezado_muestra.append(texto_crudo)
            n_imagenes = len(pagina.get_images(full=True))
            imagenes += n_imagenes
            paginas.append({
                "PaginaPDF": idx + 1,
                "EstadoTexto": "con_texto" if texto_crudo.strip() else "sin_texto_extraible",
                "TextoPDF": texto_crudo,
                "NumeroCaracteres": len(texto_crudo),
                "NumeroBloques": len(bloques),
                "ImagenesReferenciadas": n_imagenes,
                "Ancho": round(float(pagina.rect.width), 2),
                "Alto": round(float(pagina.rect.height), 2),
                "Bloques": bloques,
                "Lectura": lectura,
            })
    muestra = encabezado_muestra[0] if encabezado_muestra else ""
    tipo, confianza = _clasificar(muestra)
    return {
        "Fuente": {
            "RutaRelativa": etiqueta_ruta,
            "Nombre": ruta.name,
            "SHA256": sha,
            "BytesOriginales": ruta.stat().st_size,
            "TituloMetadatos": metadatos_pdf.get("title") or None,
            "TituloPrimeraPaginaCandidato": next((
                b["Texto"].split("\n", 1)[0] for b in paginas[0]["Bloques"]
                if b["TipoCandidato"] == "encabezado_candidato"
            ), None) if paginas else None,
            "TipoCandidato": tipo,
            "MetodoClasificacion": confianza,
            "VersionDeclaradaCandidata": _version(muestra),
            "VigenciaVerificada": False,
        },
        "Paginas": paginas,
        "Resumen": {
            "TotalPaginas": len(paginas),
            "PaginasConTexto": sum(p["EstadoTexto"] == "con_texto" for p in paginas),
            "PaginasSinTexto": [p["PaginaPDF"] for p in paginas if p["EstadoTexto"] != "con_texto"],
            "BloquesTexto": sum(p["NumeroBloques"] for p in paginas),
            "CaracteresExtraidos": sum(p["NumeroCaracteres"] for p in paginas),
            "ImagenesReferenciadas": imagenes,
            "PaginasDobleColumnaCandidatas": sum(p["Lectura"]["PosibleDobleColumna"] for p in paginas),
        }
    }


def ProcesarCorpus(directorio: str | Path, *, detener_si_falla: bool = False
                   ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Procesa los PDF que existan, no un número fijo ni una lista predefinida."""
    rutas = DescubrirPDF(directorio)
    documentos: list[dict[str, Any]] = []
    errores: list[dict[str, str]] = []
    duplicados: list[dict[str, str]] = []
    hashes: dict[str, str] = {}
    for ruta in rutas:
        try:
            doc = ProcesarPDF(ruta, carpeta_base=directorio)
            hash_actual = doc["Fuente"]["SHA256"]
            if hash_actual in hashes:
                duplicados.append({"Ruta": doc["Fuente"]["RutaRelativa"],
                                    "IgualA": hashes[hash_actual]})
            else:
                hashes[hash_actual] = doc["Fuente"]["RutaRelativa"]
            documentos.append(doc)
        except Exception as exc:
            errores.append({"Ruta": str(ruta), "Tipo": type(exc).__name__, "Detalle": str(exc)})
            if detener_si_falla:
                raise
    resumen = {
        "PDFDescubiertos": len(rutas),
        "PDFProcesados": len(documentos),
        "PDFConError": len(errores),
        "Paginas": sum(d["Resumen"]["TotalPaginas"] for d in documentos),
        "PaginasSinTexto": sum(len(d["Resumen"]["PaginasSinTexto"]) for d in documentos),
        "Bloques": sum(d["Resumen"]["BloquesTexto"] for d in documentos),
        "Caracteres": sum(d["Resumen"]["CaracteresExtraidos"] for d in documentos),
        "DocumentosDuplicados": duplicados,
        "TiposCandidatos": dict(Counter(d["Fuente"]["TipoCandidato"] for d in documentos)),
        "CoberturaDelCorpusCompleta": len(documentos) == len(rutas) and not errores,
        "CubreSemanticaDeImagenes": False,
        "IncluyeChunks": False,
        "LlamaGroq": False,
        "EvaluaVigenciaOficial": False,
    }
    auditoria = {
        "Resumen": resumen,
        "Documentos": [{"Fuente": d["Fuente"], "Resumen": d["Resumen"]} for d in documentos],
        "Errores": errores,
        "PaginasRequierenRevisionVisual": [
            {"Documento": d["Fuente"]["RutaRelativa"], "Paginas": d["Resumen"]["PaginasSinTexto"]}
            for d in documentos if d["Resumen"]["PaginasSinTexto"]
        ],
        "Advertencias": [
            "No hay OCR, por lo que imágenes, diagramas y tablas rasterizadas no se interpretan.",
            "Los encabezados son candidatos; las tablas y dos columnas requieren auditoría antes del chunking.",
            "No se omiten páginas ni se corrigen reglas originales.",
            "No se infiere la vigencia de las reglas; los documentos pueden tener alcances distintos.",
        ]
    }
    corpus = {"Esquema": "wh40k.documentos.v1", "Documentos": documentos}
    return corpus, auditoria


def _guardar_atomico_json(datos: dict[str, Any], ruta: Path, *, raiz: Path, limite: int) -> int:
    ruta = ruta.expanduser().resolve()
    raiz = raiz.expanduser().resolve()
    if not ruta.is_relative_to(raiz):
        raise ValueError("Para medir los 5 GB, las salidas deben estar dentro del proyecto")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    archivo_temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                         prefix=".rag_", dir=ruta.parent, delete=False) as f:
            archivo_temp = Path(f.name)
            json.dump(datos, f, ensure_ascii=False, indent=2)
            f.write("\n")
        # El archivo temporal ya cuenta en el tamaño; al sustituir se libera el anterior.
        ComprobarPresupuesto(raiz, limite_bytes=limite)
        # Si ya hay una salida anterior, este control es deliberadamente
        # conservador: mide temporal + salida anterior antes de sustituirla.
        os.replace(archivo_temp, ruta)
        archivo_temp = None
        return ruta.stat().st_size
    finally:
        if archivo_temp is not None:
            archivo_temp.unlink(missing_ok=True)


def GuardarCorpus(corpus: dict[str, Any], auditoria: dict[str, Any], *,
                  salida: Path = SALIDA, salida_auditoria: Path = AUDITORIA,
                  raiz: Path | None = None, limite_bytes: int = LIMITE) -> dict[str, Any]:
    raiz = Path(raiz or BACKEND).expanduser().resolve()
    salida = Path(salida).expanduser().resolve()
    salida_auditoria = Path(salida_auditoria).expanduser().resolve()
    if salida == salida_auditoria:
        raise ValueError("Corpus y auditoría deben ser archivos distintos")
    ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
    b1 = _guardar_atomico_json(corpus, salida, raiz=raiz, limite=limite_bytes)
    b2 = _guardar_atomico_json(auditoria, salida_auditoria, raiz=raiz, limite=limite_bytes)
    medicion = ComprobarPresupuesto(raiz, limite_bytes=limite_bytes)
    return {"CorpusBytes": b1, "AuditoriaBytes": b2, "Almacenamiento": medicion}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extracción universal de PDF sin generar chunks")
    parser.add_argument("--directorio", type=Path, default=DIRECTORIO_PDF)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--auditoria", type=Path, default=AUDITORIA)
    parser.add_argument("--proyecto", type=Path, default=BACKEND.parent)
    parser.add_argument("--limite-gb", type=float, default=5.0)
    parser.add_argument("--estricto", action="store_true", help="Detener al primer PDF ilegible")
    args = parser.parse_args()
    if not 0 < args.limite_gb <= 5:
        parser.error("El límite de almacenamiento debe estar entre 0 y 5 GB")
    ComprobarPresupuesto(args.proyecto, limite_bytes=int(args.limite_gb * 1e9))
    corpus, auditoria = ProcesarCorpus(args.directorio, detener_si_falla=args.estricto)
    print(f"PDF: {auditoria['Resumen']['PDFProcesados']}/{auditoria['Resumen']['PDFDescubiertos']}")
    print(f"Páginas: {auditoria['Resumen']['Paginas']}; bloques: {auditoria['Resumen']['Bloques']}")
    print(f"Páginas sin texto: {auditoria['Resumen']['PaginasSinTexto']}")
    resultado = GuardarCorpus(corpus, auditoria, salida=args.salida, salida_auditoria=args.auditoria,
                              raiz=args.proyecto, limite_bytes=int(args.limite_gb * 1e9))
    print(f"Corpus: {args.salida}")
    print(f"Auditoría: {args.auditoria}")
    print(f"Tamaño proyecto medido: {resultado['Almacenamiento']['TotalBytes']/1e9:.3f} / {args.limite_gb} GB")
    if auditoria["Errores"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
