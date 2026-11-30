"""Pruebas autónomas del procesamiento de cualquier PDF (sin Groq ni Chroma)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import fitz
import pytest

from app.Procesamiento.ProcesadorDocumentalUniversal import (
    DescubrirPDF, ProcesarPDF, ProcesarCorpus, GuardarCorpus, _clasificar,
    _limpiar_para_busqueda, _version,
)
from app.Procesamiento.AuditorAlmacenamientoRAG import (
    ComprobarPresupuesto, MedirAlmacenamiento,
)


@pytest.fixture
def pdf_ejemplo(tmp_path):
    ruta = tmp_path / "manual-arbitrario.pdf"
    with fitz.open() as pdf:
        p = pdf.new_page(width=600, height=850)
        p.insert_text((40, 60), "UNIVERSAL RULES UPDATES", fontsize=16)
        p.insert_text((40, 100), "Version 1.1", fontsize=12)
        p.insert_text((40, 140), "WHEN: At the start of the phase", fontsize=11)
        p.insert_text((40, 160), "TARGET: One friendly unit", fontsize=11)
        p.insert_text((40, 180), "EFFECT: Apply the rule without ignoring restrictions", fontsize=11)
        pdf.new_page()  # página 2 deliberadamente sin texto
        p = pdf.new_page()
        p.insert_text((40, 60), "Q: Can this unit move?", fontsize=11)
        p.insert_text((40, 80), "A: Only after its action.", fontsize=11)
        pdf.save(ruta)
    return ruta


def test_descubrir_pdf_recursivo(pdf_ejemplo, tmp_path):
    (tmp_path / "ignorar.txt").write_text("hola")
    assert DescubrirPDF(tmp_path) == [pdf_ejemplo]


def test_descubrir_pdf_no_omite_documentos_nuevos(tmp_path):
    for nombre in ("Nuevo Warhammer.pdf", "Documento Generico.PDF"):
        (tmp_path / nombre).write_bytes(b"x")
    assert len(DescubrirPDF(tmp_path)) == 2


def test_descubrir_directorio_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        DescubrirPDF(tmp_path / "no_existe")


def test_descubrir_directorio_vacio(tmp_path):
    with pytest.raises(ValueError):
        DescubrirPDF(tmp_path)


def test_procesa_todas_las_paginas_incluso_portada(pdf_ejemplo):
    r = ProcesarPDF(pdf_ejemplo)
    assert len(r["Paginas"]) == 3
    assert "UNIVERSAL RULES" in r["Paginas"][0]["TextoPDF"]


def test_registra_paginas_sin_texto_y_no_inventa_ocr(pdf_ejemplo):
    r = ProcesarPDF(pdf_ejemplo)
    assert r["Resumen"]["PaginasSinTexto"] == [2]
    assert r["Paginas"][1]["Bloques"] == []
    assert r["Paginas"][1]["TextoPDF"] == ""


def test_bloques_conservan_texto_y_coordenadas(pdf_ejemplo):
    r = ProcesarPDF(pdf_ejemplo)
    b = r["Paginas"][0]["Bloques"]
    assert any("WHEN:" in x["Texto"] for x in b)
    assert all(len(x["BBox"]) == 4 for x in b)
    assert all(x["IndicePDF"] >= 0 for x in b)


def test_when_target_effect_se_identifican_sin_interpretarlos(pdf_ejemplo):
    b = ProcesarPDF(pdf_ejemplo)["Paginas"][0]["Bloques"]
    tipos = [x["TipoCandidato"] for x in b if x["Texto"].startswith(("WHEN", "TARGET", "EFFECT"))]
    assert tipos == ["campo_regla"] * 3


def test_preguntas_respuestas_conservan_independencia(pdf_ejemplo):
    b = ProcesarPDF(pdf_ejemplo)["Paginas"][2]["Bloques"]
    assert [x["TipoCandidato"] for x in b] == ["pregunta", "respuesta"]


def test_version_no_fabricada(pdf_ejemplo):
    r = ProcesarPDF(pdf_ejemplo)
    assert r["Fuente"]["VersionDeclaradaCandidata"] == "1.1"
    assert r["Fuente"]["VigenciaVerificada"] is False


def test_version_desconocida():
    assert _version("manual sin versión") is None


def test_desconocido_no_requiere_nombre_wh40k():
    tipo, metodo = _clasificar("Un ensayo sobre narración y un capítulo")
    assert tipo == "general_no_clasificado"


def test_no_modifica_reglas_originales():
    s = "This model’s 2 lascannons can be replaced with on of the following:"
    assert _limpiar_para_busqueda(s) == s


def test_hash_reproducible(pdf_ejemplo):
    assert ProcesarPDF(pdf_ejemplo)["Fuente"]["SHA256"] == ProcesarPDF(pdf_ejemplo)["Fuente"]["SHA256"]


def test_identificacion_por_contenido_y_no_nombre(pdf_ejemplo):
    assert ProcesarPDF(pdf_ejemplo)["Fuente"]["TipoCandidato"] == "actualizacion"


def test_corpus_diferentes_pdf_sin_config_previa(pdf_ejemplo, tmp_path):
    otro = tmp_path / "nuevo.pdf"
    with fitz.open() as pdf:
        p = pdf.new_page()
        p.insert_text((20, 50), "Some independent text.")
        pdf.save(otro)
    corpus, audit = ProcesarCorpus(tmp_path)
    assert audit["Resumen"]["PDFDescubiertos"] == 2
    assert audit["Resumen"]["PDFProcesados"] == 2
    assert audit["Resumen"]["IncluyeChunks"] is False
    assert len(corpus["Documentos"]) == 2


def test_documentos_duplicados_informados(pdf_ejemplo, tmp_path):
    otro = tmp_path / "copia.pdf"
    otro.write_bytes(pdf_ejemplo.read_bytes())
    _, audit = ProcesarCorpus(tmp_path)
    assert len(audit["Resumen"]["DocumentosDuplicados"]) == 1


def test_pdf_ilegible_reportado_no_silenciado(pdf_ejemplo, tmp_path):
    (tmp_path / "roto.pdf").write_bytes(b"NOT A PDF")
    _, audit = ProcesarCorpus(tmp_path)
    assert audit["Resumen"]["PDFConError"] == 1
    assert audit["Resumen"]["CoberturaDelCorpusCompleta"] is False


def test_modo_estricto_da_error(pdf_ejemplo, tmp_path):
    (tmp_path / "roto.pdf").write_bytes(b"NOT A PDF")
    with pytest.raises(Exception):
        ProcesarCorpus(tmp_path, detener_si_falla=True)


def test_presupuesto_cuenta_archivos_de_proyecto(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "f.pdf").write_bytes(b"pdf" * 20)
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "algo").write_bytes(b"x" * 100)
    r = MedirAlmacenamiento(tmp_path, limite_bytes=200)
    assert r["TotalBytes"] == 160
    assert r["DentroDelLimite"]
    assert "documents" in r["PorDirectorioPrincipal"]
    assert ".venv" in r["PorDirectorioPrincipal"]


def test_presupuesto_rechaza_limite(tmp_path):
    (tmp_path / "grande").write_bytes(b"x" * 101)
    with pytest.raises(RuntimeError, match="excedido"):
        ComprobarPresupuesto(tmp_path, reserva_bytes=1, limite_bytes=101)


def test_presupuesto_no_sigue_symlink_fuera(tmp_path):
    afuera = tmp_path.parent / "exterior_grande.tmp"
    afuera.write_bytes(b"A" * 10000)
    try:
        (tmp_path / "enlace").symlink_to(afuera)
        r = MedirAlmacenamiento(tmp_path)
        assert r["TotalBytes"] == 0
        assert r["EnlacesSimbolicosNoSeguidos"] == 1
    finally:
        afuera.unlink(missing_ok=True)


def test_guardar_json_atomico_y_medido(pdf_ejemplo, tmp_path):
    corpus, audit = {"Documentos": []}, {"Resumen": {}}
    ruta = tmp_path / "Backend" / "preprocesos" / "docs.json"
    ruta.parent.mkdir(parents=True)
    r = GuardarCorpus(corpus, audit, salida=ruta, salida_auditoria=ruta.with_name("auditoria.json"), raiz=tmp_path)
    assert r["CorpusBytes"] > 0
    assert json.loads(ruta.read_text())["Documentos"] == []


def test_guardar_falla_fuera_de_proyecto_sin_escribir(tmp_path):
    corpus = {"Documentos": []}
    audit = {"Resumen": {}}
    fuera = tmp_path.parent / "salida_fuera.json"
    with pytest.raises(ValueError, match="dentro del proyecto"):
        GuardarCorpus(corpus, audit, salida=fuera,
                      salida_auditoria=tmp_path / "auditoria.json", raiz=tmp_path)
    assert not fuera.exists()


def test_guardar_limite_tiny_no_deja_temporales(tmp_path):
    with pytest.raises(RuntimeError):
        GuardarCorpus({"Documentos": [{"x": "A" * 1000}]}, {"Resumen": {}},
                      salida=tmp_path / "d.json", salida_auditoria=tmp_path / "a.json",
                      raiz=tmp_path, limite_bytes=100)
    assert not list(tmp_path.glob(".rag_*"))


def test_corpus_no_tiene_embeddings_ni_llamadas_remotas(pdf_ejemplo):
    _, auditoria = ProcesarCorpus(pdf_ejemplo.parent)
    assert auditoria["Resumen"]["LlamaGroq"] is False
    assert auditoria["Resumen"]["IncluyeChunks"] is False


def test_trazabilidad_en_cada_documento(pdf_ejemplo):
    r = ProcesarPDF(pdf_ejemplo, carpeta_base=pdf_ejemplo.parent)
    assert r["Fuente"]["RutaRelativa"] == pdf_ejemplo.name
    assert len(r["Fuente"]["SHA256"]) == 64
    assert all(p["PaginaPDF"] == i for i, p in enumerate(r["Paginas"], 1))


@pytest.mark.parametrize("texto,esperado", [
    ("CORE RULES\nBACKGROUND\nEvent missions...", "reglas_generales"),
    ("BLACK TEMPLARS\nFACTION PACK: VERSION 1.0\nPoints values...", "faccion"),
    ("SPACE MARINES\nFACTION PACK: VERSION 1.5\nPoints values...", "faccion"),
    ("MUNITORUM FIELD MANUAL\nVERSION 2.3\nPoints values...", "puntos"),
    ("UNIVERSAL RULES UPDATES\nVERSION 1.1", "actualizacion"),
    ("WORLD CHAMPIONSHIPS RULES UPDATES - NOVEMBER 2026\nCore rules", "campeonato"),
    ("1\nINTRODUCTION\nWelcome to the Warhammer Event Companion!", "evento"),
])
def test_clasificador_no_confunde_menciones_secundarias(texto, esperado):
    assert _clasificar(texto)[0] == esperado
