"""Pruebas del chunking documental, independientes de los simuladores."""

from copy import deepcopy
import json

import pytest

from app.Procesamiento.GeneradorChunks import AuditarChunks, GenerarChunks, main


@pytest.fixture
def ficha():
    return {
        "Unidad": "ESCUDRA DE PRUEBA",
        "Documento": "faction_pack_space-marines.pdf",
        "EsLegends": True,
        "Paginas": [
            {"Pagina": 10, "Texto": "ESCUDRA DE PRUEBA\nLEADER\nCan attach to allied squad.\nTRANSPORT\nCapacity 6."},
            {"Pagina": 11, "Texto": "WARGEAR OPTIONS\nA model can replace its bolt pistol.\nUNIT COMPOSITION"},
        ],
        "Caracteristicas": [{"M": '6"', "T": "4", "SV": "3+", "W": "2", "LD": "6+", "OC": "1"}],
        "EquipamientoInicial": [
            {"Sujeto": "Every model", "Elementos": [{"Cantidad": 1, "Nombre": "bolt pistol"}],
             "Pagina": 11, "TextoFuente": "bolt pistol"}
        ],
        "Secciones": {
            "Habilidades": [{"Pagina": 10, "Encabezado": "ABILITIES", "Texto": "Oath of Moment: Applies to this unit."}],
            "HabilidadesEquipo": [],
            "Composicion": [{"Pagina": 11, "Encabezado": "UNIT COMPOSITION",
                             "Texto": "1 Sergeant\n4-9 Troopers.\nEvery model is equipped with: bolt pistol."}],
            "ReglasDanio": [],
            "OpcionesEquipo": [{"Pagina": 11, "Encabezado": "WARGEAR OPTIONS",
                                "Texto": "A model can replace its bolt pistol."}],
        },
        "Armas": {
            "Disparo": [
                {"Nombre": "Plasma rifle – standard", "Pagina": 10,
                 "Rango": '24"', "A": "1", "BS": "3+", "S": "7", "AP": "-2", "D": "1", "Habilidades": []},
                {"Nombre": "Plasma rifle – supercharge", "Pagina": 10,
                 "Rango": '24"', "A": "1", "BS": "3+", "S": "8", "AP": "-3", "D": "2", "Habilidades": ["HAZARDOUS"]},
            ],
            "CuerpoACuerpo": [{"Nombre": "Plasma rifle – strike", "Pagina": 10,
                                 "Rango": "Melee", "A": "3", "WS": "3+", "S": "4", "AP": "0", "D": "1"}],
        },
        "OpcionesEquipo": {
            "Reglas": [
                {"Regla": "The Sergeant's bolt pistol can be replaced with one of the following:",
                 "Alternativas": ["1 plasma pistol*", "1 combi-weapon"], "Pagina": 11},
                {"Regla": "Every model can carry one shield.", "Alternativas": [], "Pagina": 11},
            ],
            "Notas": [{"Marcador": "*", "Texto": "See the external armoury card.", "Pagina": 11}],
        },
        "InterpretacionOpciones": {"Estructuradas": [
            {"ReglaOriginal": "The Sergeant's bolt pistol can be replaced with one of the following:",
             "Pagina": 11, "Tipo": "Sustitucion"}], "Pendientes": []},
        "InterpretacionRestricciones": {"Interpretadas": [], "Pendientes": []},
        "InterpretacionCompuestas": {"Compuestas": [], "Pendientes": []},
    }


def _tipo(chunks, seccion):
    return [c for c in chunks if c["metadata"]["seccion"] == seccion]


def test_reglas_conservan_encabezado_y_todas_alternativas_en_un_chunk(ficha):
    reglas = _tipo(GenerarChunks([ficha]), "opciones_equipo")
    assert len(reglas) == 2
    assert "The Sergeant's bolt pistol" in reglas[0]["contenido"]
    assert "1 plasma pistol*" in reglas[0]["contenido"]
    assert "1 combi-weapon" in reglas[0]["contenido"]
    assert len(reglas[0]["control"]["alternativas_originales"]) == 2


def test_notas_vinculadas_conservan_asteriscos_y_texto(ficha):
    chunk = _tipo(GenerarChunks([ficha]), "opciones_equipo")[0]
    assert "Nota *: See the external armoury card." in chunk["contenido"]
    assert chunk["control"]["notas_vinculadas"][0]["Marcador"] == "*"
    assert chunk["control"]["marcadores_sin_nota"] == []


def test_nota_no_se_asocia_a_regla_sin_marcador(ficha):
    chunk = _tipo(GenerarChunks([ficha]), "opciones_equipo")[1]
    assert "See the external armoury" not in chunk["contenido"]
    assert not chunk["control"]["notas_vinculadas"]


def test_doble_asterisco_no_se_interpreta_como_uno(ficha):
    ficha["OpcionesEquipo"]["Reglas"][0]["Alternativas"] = ["1 combi-weapon**"]
    ficha["OpcionesEquipo"]["Notas"].append({"Marcador": "**", "Pagina": 11, "Texto": "Double marker profile."})
    regla = _tipo(GenerarChunks([ficha]), "opciones_equipo")[0]
    assert "Nota **: Double marker profile." in regla["contenido"]
    assert "Nota *: See the external armoury card." not in regla["contenido"]


def test_notas_de_otra_pagina_no_se_mezclan(ficha):
    ficha["OpcionesEquipo"]["Notas"][0]["Pagina"] = 10
    regla = _tipo(GenerarChunks([ficha]), "opciones_equipo")[0]
    assert "See the external armoury" not in regla["contenido"]
    assert regla["control"]["marcadores_sin_nota"] == ["*"]
    assert regla["metadata"]["requiere_revision"] is True


def test_notas_sin_asociacion_se_conservan_aparte(ficha):
    ficha["OpcionesEquipo"]["Notas"].append({"Marcador": "**", "Pagina": 11, "Texto": "Unlinked note."})
    chunks = GenerarChunks([ficha])
    notas = _tipo(chunks, "nota_equipo_sin_vinculo")
    assert len(notas) == 1
    assert "Unlinked note." in notas[0]["contenido"]


def test_regla_sin_alternativas_no_se_descarta(ficha):
    regla = _tipo(GenerarChunks([ficha]), "opciones_equipo")[1]
    assert "Every model can carry one shield." in regla["contenido"]
    assert regla["control"]["alternativas_originales"] == []


def test_reglas_con_igual_texto_tienen_ids_distintos(ficha):
    ficha["OpcionesEquipo"]["Reglas"].append(deepcopy(ficha["OpcionesEquipo"]["Reglas"][0]))
    chunks = _tipo(GenerarChunks([ficha]), "opciones_equipo")
    assert chunks[0]["contenido"] == chunks[2]["contenido"]
    assert chunks[0]["id"] != chunks[2]["id"]


def test_ids_y_orden_son_deterministas(ficha):
    assert GenerarChunks([ficha]) == GenerarChunks([ficha])


def test_generador_no_modifica_json_original(ficha):
    original = deepcopy(ficha)
    GenerarChunks([ficha])
    assert original == ficha


def test_perfiles_standard_y_supercharge_permanecen_juntos(ficha):
    armas = _tipo(GenerarChunks([ficha]), "arma_disparo")
    assert len(armas) == 1
    assert "Plasma rifle – standard" in armas[0]["contenido"]
    assert "Plasma rifle – supercharge" in armas[0]["contenido"]
    assert "HAZARDOUS" in armas[0]["contenido"]
    assert armas[0]["control"]["cantidad_perfiles"] == 2


def test_armas_de_disparo_y_cuerpo_a_cuerpo_no_se_mezclan(ficha):
    chunks = GenerarChunks([ficha])
    assert len(_tipo(chunks, "arma_cuerpo_a_cuerpo")) == 1
    assert "Plasma rifle – strike" not in _tipo(chunks, "arma_disparo")[0]["contenido"]


def test_caracteristicas_sin_pagina_exacta_no_inventan_pagina(ficha):
    chunk = _tipo(GenerarChunks([ficha]), "caracteristicas")[0]
    assert "pagina" not in chunk["metadata"]
    assert chunk["metadata"]["paginas"] == "10,11"
    assert "T: 4" in chunk["contenido"]


def test_equipo_inicial_conserva_texto_y_sujeto(ficha):
    chunk = _tipo(GenerarChunks([ficha]), "equipamiento_inicial")[0]
    assert "Every model" in chunk["contenido"]
    assert "bolt pistol" in chunk["contenido"]
    assert chunk["metadata"]["pagina"] == 11


def test_composicion_y_opciones_separadas(ficha):
    chunks = GenerarChunks([ficha])
    assert len(_tipo(chunks, "composicion")) == 1
    assert "1 Sergeant" in _tipo(chunks, "composicion")[0]["contenido"]
    assert "1 plasma pistol*" not in _tipo(chunks, "composicion")[0]["contenido"]


def test_respaldo_conserva_texto_lider_y_transporte(ficha):
    respaldo = _tipo(GenerarChunks([ficha]), "pagina_respaldo")
    assert len(respaldo) == 2
    assert "LEADER\nCan attach" in respaldo[0]["contenido"]
    assert "TRANSPORT\nCapacity 6." in respaldo[0]["contenido"]
    assert respaldo[0]["metadata"]["es_respaldo"] is True


def test_se_puede_excluir_respaldo_para_indexacion_selectiva(ficha):
    assert not _tipo(GenerarChunks([ficha], incluir_respaldo=False), "pagina_respaldo")


def test_metadatos_son_escalares_aptos_para_chromadb(ficha):
    for c in GenerarChunks([ficha]):
        assert all(type(v) in (str, int, float, bool) for v in c["metadata"].values())
        assert c["metadata"]["documento"] == ficha["Documento"]
        assert c["metadata"]["unidad"] == ficha["Unidad"]
        assert c["metadata"]["faccion_documento"] == "Space Marines"


def test_documentos_distintos_no_comparten_ids(ficha):
    otra = deepcopy(ficha)
    otra["Documento"] = "eng_faction_pack_black_templars.pdf"
    a = GenerarChunks([ficha, otra])
    ids = [c["id"] for c in a]
    assert len(ids) == len(set(ids))
    assert any(c["metadata"]["faccion_documento"] == "Black Templars" for c in a)


def test_fichas_de_unidades_distintas_no_comparten_ids(ficha):
    otra = deepcopy(ficha)
    otra["Unidad"] = "OTRA UNIDAD"
    a = GenerarChunks([ficha, otra])
    assert len({c["id"] for c in a}) == len(a)


def test_no_permite_duplicar_ficha_de_misma_unidad_y_documento(ficha):
    with pytest.raises(ValueError, match="Ficha duplicada"):
        GenerarChunks([ficha, deepcopy(ficha)])


def test_no_permite_ficha_sin_documento_ni_unidad(ficha):
    ficha["Documento"] = ""
    with pytest.raises(ValueError, match="documento"):
        GenerarChunks([ficha])


def test_no_permite_entrada_vacia():
    with pytest.raises(ValueError, match="lista no vacía"):
        GenerarChunks([])


def test_no_permite_regla_vacia(ficha):
    ficha["OpcionesEquipo"]["Reglas"][0]["Regla"] = ""
    with pytest.raises(ValueError, match="Regla vacía"):
        GenerarChunks([ficha])


def test_no_corta_reglas_largas_y_las_marca(ficha):
    ficha["OpcionesEquipo"]["Reglas"][0]["Alternativas"] += ["1 laser weapon"] * 30
    reglas = _tipo(GenerarChunks([ficha], max_caracteres_recomendado=150), "opciones_equipo")
    assert reglas[0]["contenido"].count("1 laser weapon") == 30
    assert reglas[0]["metadata"]["requiere_revision"] is True
    assert "ChunkExtensoSinCortar" in reglas[0]["control"]["advertencias"]


def test_auditoria_cuenta_reglas_perfiles_y_paginas(ficha):
    chunks = GenerarChunks([ficha])
    resumen = AuditarChunks([ficha], chunks)["Resumen"]
    assert resumen["ReglasOriginales"] == resumen["ReglasEnChunks"] == 2
    assert resumen["PerfilesArmaOriginales"] == resumen["PerfilesArmaEnChunks"] == 3
    assert resumen["ChunksRespaldo"] == resumen["PaginasOriginales"] == 2
    assert resumen["IntegridadEstructurada"] is True
    assert resumen["CertificaLegalidad"] is False


def test_auditoria_detecta_perfil_faltante(ficha):
    chunks = GenerarChunks([ficha])
    chunks = [c for c in chunks if c["metadata"]["seccion"] != "arma_disparo"]
    assert "PerfilesDeArmasNoCoinciden" in AuditarChunks([ficha], chunks)["ProblemasIntegridad"]


def test_auditoria_detecta_pendientes_sin_corregir_original(ficha):
    reglas = _tipo(GenerarChunks([ficha]), "opciones_equipo")
    assert reglas[1]["metadata"]["estado_interpretacion"] == "Pendiente"
    assert AuditarChunks([ficha], GenerarChunks([ficha]))["Resumen"]["ReglasPendientesDeInterpretacion"] == 1


def test_cli_escribe_archivos_sin_dependencias_externas(ficha, tmp_path):
    entrada = tmp_path / "entrada.json"
    salida = tmp_path / "chunks.json"
    auditoria = tmp_path / "auditoria.json"
    entrada.write_text(json.dumps([ficha]), encoding="utf-8")
    codigo = main(["--entrada", str(entrada), "--salida", str(salida),
                   "--auditoria", str(auditoria), "--sin-respaldo"])
    assert codigo == 0
    assert len(json.loads(salida.read_text(encoding="utf-8"))) > 0
    assert json.loads(auditoria.read_text(encoding="utf-8"))["Resumen"]["ChunksRespaldo"] == 0


def test_auditoria_detecta_alternativa_modificada(ficha):
    chunks = GenerarChunks([ficha])
    opcion = _tipo(chunks, "opciones_equipo")[0]
    opcion["control"]["alternativas_originales"][0] = "1 arma inventada"
    assert "ReglasOAlternativasNoCoinciden" in AuditarChunks([ficha], chunks)["ProblemasIntegridad"]


def test_auditoria_detecta_composicion_perdida(ficha):
    chunks = [c for c in GenerarChunks([ficha]) if c["metadata"]["seccion"] != "composicion"]
    assert "SeccionesNoCoinciden" in AuditarChunks([ficha], chunks)["ProblemasIntegridad"]


def test_auditoria_detecta_equipamiento_inicial_perdido(ficha):
    chunks = [c for c in GenerarChunks([ficha]) if c["metadata"]["seccion"] != "equipamiento_inicial"]
    assert "EquipamientoInicialNoCoincide" in AuditarChunks([ficha], chunks)["ProblemasIntegridad"]


def test_auditoria_detecta_caracteristicas_perdidas(ficha):
    chunks = [c for c in GenerarChunks([ficha]) if c["metadata"]["seccion"] != "caracteristicas"]
    assert "CaracteristicasNoCoinciden" in AuditarChunks([ficha], chunks)["ProblemasIntegridad"]


def test_modificar_control_del_chunk_no_modifica_la_ficha(ficha):
    original = deepcopy(ficha)
    chunk = _tipo(GenerarChunks([ficha]), "opciones_equipo")[0]
    chunk["control"]["alternativas_originales"].append("arma inventada")
    chunk["control"]["notas_vinculadas"][0]["Texto"] = "modificado"
    assert ficha == original
