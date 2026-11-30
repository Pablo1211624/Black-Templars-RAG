"""Capa optativa y conservadora de INTERPRETACIONES PROPUESTAS para 4 erratas.

NO corrige el PDF, NO reescribe OpcionesEquipo.Reglas y NO declara que las
propuestas sean una errata oficial subsanada. Verifica una lista blanca de
unidad, documento, página, encabezado y todas las alternativas. Ante cualquier
cambio o ambigüedad, se abstiene. Las reglas derivadas viven EXCLUSIVAMENTE en
una copia, con `ReglaOriginal` idéntica al texto fuente y marca explícita.

Esta etapa no incorpora la elección obligatoria del TECHMARINE ON BIKE.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

DOCUMENTO = "eng_08-06_warhammer40000_faction_pack_space-marines-nd2ezs5yzn-wxe2nf2ckk.pdf"

# No es un corrector ortográfico general. Cada entrada procede de una
# declaración concreta del PDF, revisada en la misma página.
CASOS = (
    {
        "Id": "EV-VANGUARD-120", "Unidad": "VANGUARD VETERAN SQUAD", "Pagina": 120,
        "IndiceDeclaracion": 0,
        "ReglaOriginal": "Any number of models can each have their bolt pistol replaced one of the following:",
        "TextoInterpretativo": "Any number of models can each have their bolt pistol replaced with one of the following:",
        "Alternativas": (
            "1 storm shield", "1 grav-pistol", "1 hand flamer", "1 inferno pistol", "1 plasma pistol",
        ),
        "Fuente": "Restricciones", "Tipo": "Sustitucion", "Sujeto": "models",
        "OrigenTexto": "bolt pistol", "Restriccion": {"Tipo": "CualquierCantidad", "Maximo": None, "PorCada": None},
        "Motivo": "Falta 'with' antes de 'one of the following'.",
    },
    {
        "Id": "EV-RELIC-132", "Unidad": "RELIC TERMINATOR SQUAD", "Pagina": 132,
        "IndiceDeclaracion": 4,
        "ReglaOriginal": "Any number of models can each have their power fist replaced with one 1 chainfist.",
        "TextoInterpretativo": "Any number of models can each have their power fist replaced with 1 chainfist.",
        "Alternativas": (),
        "Fuente": "Restricciones", "Tipo": "Sustitucion", "Sujeto": "models",
        "OrigenTexto": "power fist", "Restriccion": {"Tipo": "CualquierCantidad", "Maximo": None, "PorCada": None},
        "Motivo": "Contiene los cuantificadores duplicados 'one 1'.",
    },
    {
        "Id": "EV-MASTODON-211", "Unidad": "MASTODON", "Pagina": 211,
        "IndiceDeclaracion": 1,
        "ReglaOriginal": "This model’s 2 lascannons can be replaced with on of the following:",
        "TextoInterpretativo": "This model’s 2 lascannons can be replaced with one of the following:",
        "Alternativas": ("2 heavy bolters", "2 heavy flamers", "2 volkite culverins"),
        "Fuente": "Opciones", "Tipo": "Sustitucion", "Sujeto": "This model",
        "OrigenTexto": "2 lascannons", "Restriccion": None,
        "Motivo": "El encabezado dice 'on of', no 'one of'. No se toca 'volite' en otra regla.",
    },
    {
        "Id": "EV-TARANTULA-215", "Unidad": "TARANTULA SENTRY BATTERY", "Pagina": 215,
        "IndiceDeclaracion": 0,
        "ReglaOriginal": "This model’s twin heavy bolter replaced with 1 twin lascannon.",
        "TextoInterpretativo": "This model’s twin heavy bolter can be replaced with 1 twin lascannon.",
        "Alternativas": (),
        "Fuente": "Opciones", "Tipo": "Sustitucion", "Sujeto": "This model",
        "OrigenTexto": "twin heavy bolter", "Restriccion": None,
        "Motivo": "Falta la expresión 'can be' antes de 'replaced'.",
    },
)

CONTENEDORES = {
    "Opciones": ("InterpretacionOpciones", "Estructuradas"),
    "Restricciones": ("InterpretacionRestricciones", "Interpretadas"),
}


def _Coincidencias(Fichas, Caso):
    """Encuentra una ÚNICA ficha y la declaración íntegra, no solo el título."""
    if not isinstance(Fichas, list):
        raise TypeError("Fichas debe ser una lista")
    Encontradas = []
    for IndiceFicha, Ficha in enumerate(Fichas):
        if not isinstance(Ficha, dict):
            continue
        if Ficha.get("Unidad") != Caso["Unidad"] or Ficha.get("Documento") != DOCUMENTO:
            continue
        Declaraciones = Ficha.get("OpcionesEquipo", {}).get("Reglas", [])
        if not isinstance(Declaraciones, list):
            continue
        Indice = Caso["IndiceDeclaracion"]
        if Indice >= len(Declaraciones) or not isinstance(Declaraciones[Indice], dict):
            continue
        Declaracion = Declaraciones[Indice]
        if (Declaracion.get("Pagina") == Caso["Pagina"]
                and Declaracion.get("Regla") == Caso["ReglaOriginal"]
                and Declaracion.get("Alternativas") == list(Caso["Alternativas"])):
            Encontradas.append((IndiceFicha, Ficha))
    return Encontradas


def _YaInterpretada(Ficha, Caso):
    """Una coincidencia previa se deja intacta; jamás se crean dos reglas iguales."""
    for Fuente, (Contenedor, Campo) in CONTENEDORES.items():
        for Regla in Ficha.get(Contenedor, {}).get(Campo, []):
            if (isinstance(Regla, dict) and Regla.get("Pagina") == Caso["Pagina"]
                    and Regla.get("ReglaOriginal") == Caso["ReglaOriginal"]):
                return True
    return False


def _NuevaRegla(Caso):
    """Estructura utilizada por los simuladores, con fuente SIN modificar."""
    Destinos = list(Caso["Alternativas"])
    if not Destinos:
        # Las declaraciones directas, sin viñetas, incluyen el destino en el título.
        Destinos = ["1 chainfist"] if Caso["Id"] == "EV-RELIC-132" else ["1 twin lascannon"]
    Regla = {
        "ReglaOriginal": Caso["ReglaOriginal"], "Pagina": Caso["Pagina"],
        "Tipo": Caso["Tipo"], "Sujeto": Caso["Sujeto"],
        "OrigenTexto": Caso["OrigenTexto"], "DestinosTexto": Destinos,
        "Eleccion": "UnaDeVarias" if len(Destinos) > 1 else "Directa",
        "CorreccionDocumentada": {
            "Id": Caso["Id"], "TextoInterpretativo": Caso["TextoInterpretativo"],
            "TextoFuenteIntacto": Caso["ReglaOriginal"],
            "Estado": "HipotesisInterpretativaNoOficial",
            "Pagina": Caso["Pagina"], "Motivo": Caso["Motivo"],
        },
    }
    if Caso["Fuente"] == "Restricciones":
        Regla["Restriccion"] = deepcopy(Caso["Restriccion"])
    return Regla


def CrearVistaConErratasDocumentadas(Fichas):
    """Devuelve (COPIA, informe). La entrada nunca se altera.

    Solo incorpora propuestas tras verificar coincidencia exacta; una errata
    parecida en una ficha distinta NO habilita una excepción global.
    """
    Vista = deepcopy(Fichas)
    if not isinstance(Vista, list):
        raise TypeError("Fichas debe ser una lista")
    Registros = []
    for Caso in CASOS:
        Base = {
            "Id": Caso["Id"], "Unidad": Caso["Unidad"], "Documento": DOCUMENTO,
            "Pagina": Caso["Pagina"], "IndiceDeclaracion": Caso["IndiceDeclaracion"],
            "ReglaOriginal": Caso["ReglaOriginal"],
            "TextoInterpretativo": Caso["TextoInterpretativo"],
            "AlternativasOriginales": list(Caso["Alternativas"]),
            "FuentePropuesta": Caso["Fuente"], "Motivo": Caso["Motivo"],
            "Estado": None, "IndiceReglaPropuesta": None,
            "CertificaLegalidad": False,
        }
        Candidatas = _Coincidencias(Vista, Caso)
        if len(Candidatas) != 1:
            Base["Estado"] = "CoincidenciaAmbigua" if Candidatas else "SinCoincidenciaExacta"
        else:
            _, Ficha = Candidatas[0]
            if _YaInterpretada(Ficha, Caso):
                Base["Estado"] = "YaInterpretadaNoModificada"
            else:
                Categoria, Campo = CONTENEDORES[Caso["Fuente"]]
                Contenedor = Ficha.setdefault(Categoria, {})
                Existentes = Contenedor.setdefault(Campo, [])
                if not isinstance(Existentes, list):
                    Base["Estado"] = "ContenedorInvalido"
                else:
                    Base["IndiceReglaPropuesta"] = len(Existentes)
                    Existentes.append(_NuevaRegla(Caso))
                    Base["Estado"] = "PropuestaEnVista"
        Registros.append(Base)
    Resumen = {
        "CasosDocumentados": len(CASOS),
        "PropuestasEnVista": sum(R["Estado"] == "PropuestaEnVista" for R in Registros),
        "CasosSinAplicar": sum(R["Estado"] != "PropuestaEnVista" for R in Registros),
        "FuenteOriginalIntacta": True,
        "EsInterpretacionOficial": False,
        "CertificaLegalidad": False,
    }
    return Vista, {"Resumen": Resumen, "Casos": Registros}


def _CargarFichas(Entrada):
    return json.loads(Path(Entrada).read_text(encoding="utf-8"))


if __name__ == "__main__":
    Fichas = _CargarFichas("preprocesos/PdfExtraccionFichasReporte.json")
    Vista, Informe = CrearVistaConErratasDocumentadas(Fichas)
    Carpeta = Path("preprocesos")
    Carpeta.mkdir(exist_ok=True)
    (Carpeta / "VistaInterpretativaErratas.json").write_text(
        json.dumps(Vista, ensure_ascii=False, indent=2), encoding="utf-8")
    (Carpeta / "AuditoriaErratasDocumentadas.json").write_text(
        json.dumps(Informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Erratas documentadas:", Informe["Resumen"]["CasosDocumentados"])
    print("Propuestas en vista separada:", Informe["Resumen"]["PropuestasEnVista"])
    for Caso in Informe["Casos"]:
        print(Caso["Id"], Caso["Estado"])
    print("No se modificó PdfExtraccionFichasReporte.json")
    print("Vista: preprocesos/VistaInterpretativaErratas.json")
    print("Auditoría: preprocesos/AuditoriaErratasDocumentadas.json")
