"""Resolución conservadora de marcadores de WARGEAR OPTIONS.

Un asterisco que apunta ÚNICAMENTE a un perfil externo identifica un objeto de
inventario; NO incorpora el perfil, no declara legalidad y no añade reglas del
Armoury que aún no han sido ingeridas. Conserva el texto, página y nota fuente.

La nota exacta «Maximum one per model.» se aplica al elemento marcado.
Las notas desconocidas o sin vínculo unívoco NO se ejecutan.
No modifica el diccionario de la ficha ni las reglas interpretadas.
"""

import re


MARCADOR_FINAL = re.compile(r"(?P<cuerpo>.*?)\s*(?P<marcador>\*+)$", re.DOTALL)
# Solo se atribuye el límite al ÚLTIMO elemento (justo antes del marcador).
# Ej.: «1 close combat weapon and 1 relic shield*» limita relic shield,
# no close combat weapon. En casos no reconocidos no se adivina el equipo.
ULTIMO_ELEMENTO = re.compile(
    r"(?:^|\band\s+)(?P<cantidad>[1-9]\d*)\s+"
    r"(?P<nombre>[a-z][a-z'’\- ]*)$", re.IGNORECASE
)



def ResolverNotaDestino(Ficha, Regla, DestinoTexto):
    """Devuelve (texto_sin_marcador, referencia_o_none, motivo_o_none).

    Sin marcadores, el texto se conserva sin transformación. Para un marcador,
    exige una sola nota con el mismo símbolo y página de la regla interpretada.
    El texto fuente original siempre queda en 'AlternativaOriginal'.
    """
    if not isinstance(DestinoTexto, str):
        return None, None, "DestinoNoDesglosable"
    if "*" not in DestinoTexto:
        return DestinoTexto, None, None

    Match = MARCADOR_FINAL.fullmatch(DestinoTexto.strip())
    if Match is None:
        return None, None, "MarcadorEnPosicionNoSoportada"
    Cuerpo = Match.group("cuerpo").strip()
    Marcador = Match.group("marcador")
    if not Cuerpo or "*" in Cuerpo:
        return None, None, "MarcadorEnPosicionNoSoportada"
    if not isinstance(Ficha, dict) or not isinstance(Regla, dict):
        return None, None, "NotaSinVinculoUnivoco"
    Pagina = Regla.get("Pagina")
    if type(Pagina) is not int:
        return None, None, "NotaSinVinculoUnivoco"
    Opciones = Ficha.get("OpcionesEquipo") or {}
    Notas = Opciones.get("Notas", []) if isinstance(Opciones, dict) else []
    if not isinstance(Notas, list):
        return None, None, "NotaSinVinculoUnivoco"
    Coincidentes = [
        N for N in Notas if isinstance(N, dict)
        and N.get("Marcador") == Marcador
        and N.get("Pagina") == Pagina
    ]
    if len(Coincidentes) != 1:
        return None, None, "NotaSinVinculoUnivoco"
    # No basta encontrar una nota en la página: también debe existir la
    # declaración original que contiene esa alternativa, de manera unívoca.
    Declaraciones = Opciones.get("Reglas", [])
    if not isinstance(Declaraciones, list):
        return None, None, "AlternativaNoLocalizadaEnExtraccion"
    Vinculos = [
        D for D in Declaraciones if isinstance(D, dict)
        and D.get("Pagina") == Pagina
        and D.get("Regla") == Regla.get("ReglaOriginal")
        and DestinoTexto in D.get("Alternativas", [])
    ]
    if len(Vinculos) > 1:
        # Dos reglas de KRATOS pueden compartir el mismo encabezado Y una
        # alternativa. La lista íntegra de destinos discrimina la declaración.
        Destinos = Regla.get("DestinosTexto")
        Vinculos = [
            D for D in Vinculos
            if isinstance(Destinos, list) and D.get("Alternativas") == Destinos
        ]
    if len(Vinculos) != 1:
        return None, None, "AlternativaNoLocalizadaEnExtraccion"
    TextoNota = Coincidentes[0].get("Texto")
    if not isinstance(TextoNota, str):
        return None, None, "NotaNoSoportada"
    Normalizado = " ".join(TextoNota.casefold().split())
    Referencia = {
        "Marcador": Marcador,
        "Pagina": Pagina,
        "TextoNota": TextoNota,
        "AlternativaOriginal": DestinoTexto,
        "DestinoParaInventario": Cuerpo,
    }
    if re.fullmatch(r"maximum one per model\.?", Normalizado):
        Elemento = ULTIMO_ELEMENTO.search(Cuerpo)
        if Elemento is None:
            Referencia["Tipo"] = "LimiteAdicional"
            return None, Referencia, "ElementoLimitadoNoIdentificado"
        Nombre = Elemento.group("nombre").strip()
        # No aceptar otros operadores/textos complejos en el último objeto.
        if not Nombre or " and " in Nombre.casefold():
            Referencia["Tipo"] = "LimiteAdicional"
            return None, Referencia, "ElementoLimitadoNoIdentificado"
        Referencia.update({
            "Tipo": "LimiteAdicional",
            "EquipoLimitado": Nombre,
            "MaximoPorModelo": 1,
        })
        return Cuerpo, Referencia, None
    if "profile for this weapon" in Normalizado and "found on" in Normalizado:
        Referencia.update({
            "Tipo": "ReferenciaPerfilArma",
            "EstadoPerfil": "PerfilExternoNoVerificado",
        })
        return Cuerpo, Referencia, None
    Referencia["Tipo"] = "NotaNoClasificada"
    return None, Referencia, "NotaNoSoportada"
