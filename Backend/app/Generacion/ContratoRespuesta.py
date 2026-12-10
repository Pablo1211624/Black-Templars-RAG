"""Contrato de respuesta trazable, sin modelos ni dependencias externas.

Las funciones de este módulo NO comprueban inferencia lógica en lenguaje natural.
Producen alertas explicables sobre cobertura que requieren revisión cuando
la coincidencia literal no basta para justificar una respuesta.
"""
from __future__ import annotations

import re
import unicodedata


def _normalizar(texto: str) -> str:
    t = ''.join(c for c in unicodedata.normalize('NFKD', str(texto).casefold())
                if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', t)


def ResumirContrato(afirmaciones: list[dict]) -> dict:
    """Datos aprovechables por el frontend sin llamar de nuevo a Groq."""
    return {
        'respuesta_directa': str(afirmaciones[0].get('texto', '')) if afirmaciones else '',
        'sujeto': str(afirmaciones[0].get('sujeto', '')) if afirmaciones else '',
        'condiciones': [a['texto'] for a in afirmaciones if a.get('funcion') == 'condicion'],
        'limites': [a['texto'] for a in afirmaciones if a.get('funcion') == 'limite'],
        'formato': 'roles_v2' if any('funcion' in a for a in afirmaciones) else 'historico',
        'certificacion_semantica': False,
    }


def AlertasContrato(pregunta: str, afirmaciones: list[dict],
                    pasajes: dict[str, dict]) -> list[dict]:
    """Señales de omisiones de alta especificidad; no equivalen a NLI.

    Evita comparar todas las palabras/números de la fuente: una página puede
    contener reglas vecinas irrelevantes. Analiza únicamente los pasajes
    CITA DOS por el generador y restricciones explícitamente preguntadas.
    """
    if not afirmaciones:
        return []
    respuesta = _normalizar(' '.join(str(a.get('texto', '')) for a in afirmaciones))
    q = _normalizar(pregunta)
    alertas = []
    pasajes_citados = {a.get('pasaje') for a in afirmaciones if isinstance(a, dict)}
    for ident in pasajes_citados:
        p = pasajes.get(ident)
        if not isinstance(p, dict):
            continue
        original = _normalizar(str(p.get('texto', '')))
        # Distinción de alcance general: «Adeptus Astartes model only»
        # restringe quién equipa la mejora, pero «models in the bearer's unit»
        # define a quién beneficia el efecto. Un modelo equipado NO es lo
        # mismo que los modelos de su unidad. Activar esta comprobación solo
        # cuando la pregunta pida el beneficiario para evitar falsas alarmas.
        pregunta_beneficiario = bool(re.search(
            r'\b(?:a quien|a quienes|quien recibe|quienes reciben|'
            r'que modelos|cuales modelos|que unidades|beneficia|se benefician|'
            r'a que unidad|a cuales unidades)\b', q))
        alcance_unidad_portador = bool(re.search(
            r'\bmodels?\s+in\s+(?:the\s+)?bearer(?:[\'’]?s)?\s+unit\b', original))
        menciona_unidad_portador = bool(re.search(
            r'\bunidad\b.{0,75}\b(?:portador|portadora|poseedor|bearer)\b|'
            r'\b(?:portador|portadora|poseedor|bearer)\b.{0,75}\bunidad\b|'
            r'\b(?:en|de|a)\s+su\s+unidad\b|'
            r'\bunidad\s+que\s+lidera\b', respuesta))
        if (pregunta_beneficiario and alcance_unidad_portador
                and not menciona_unidad_portador):
            alertas.append({
                'afirmacion': 0, 'tipo': 'AlcanceBeneficiariosNoPreservado',
                'detalle': 'La fuente beneficia a los modelos de la unidad del '
                           'portador, no solo al modelo que equipa la mejora.'})
        # Solo si la fuente identifica explícitamente una exclusión y los
        # nombres técnicos afectados (no deducir traducciones de keywords).
        marcador = re.search(r'\b(?:excluding|except|other than|unless)\b', original)
        segmento = original[marcador.start():marcador.start()+145] if marcador else ''
        exclusion = bool(marcador)
        tecnicos = [t for t in ('monster', 'vehicle', 'character', 'titanic', 'psyker')
                    if re.search(rf'(?<!\w){t}(?!\w)', segmento)]
        # Dos keywords muy próximas a una exclusión proporcionan evidencia
        # fuerte; sin ellas, evitar falsos positivos en pasajes narrativos.
        # Una exclusión en un pasaje de varias reglas NO necesariamente
        # limita el efecto consultado. Evitar el falso positivo de tratar
        # todas las keywords de una página como requisitos de la pregunta.
        pregunta_sobre_exclusiones = bool(re.search(
            r'\b(?:excepcion|excepciones|excluye|excluidos|exclusion|'
            r'no afecta|a que unidades|contra que|que objetivos|'
            r'cuales objetivos|restricciones|limitaciones)\b', q))
        # Si la exclusión forma parte del propio campo EFFECT consultado,
        # sigue siendo esencial aunque el usuario solo pregunte por su efecto.
        en_mismo_efecto = bool(
            marcador and re.search(r'\b(?:efecto|hace|concede|otorga)\b', q)
            and re.search(r'\bEFFECT\s*:', original[:marcador.start()], re.I)
            and (marcador.start() - original[:marcador.start()].rfind('effect:') < 180)
        )
        if ((pregunta_sobre_exclusiones or en_mismo_efecto)
                and exclusion and len(tecnicos) >= 2
                and all(t not in respuesta for t in tecnicos[:2])):
            alertas.append({'afirmacion': 0, 'tipo': 'ExcepcionKeywordOmitida',
                            'detalle': f'Una exclusión explícita ({", ".join(tecnicos)}) no está reflejada.'})
        # Una pregunta sobre duración no puede responder con el efecto solo.
        if (re.search(r'\b(?:hasta cuando|cuanto dura|duracion|hasta que)\b', q)
            and re.search(r'\b(?:until|at the end of|at the start of)\b', original)
            and not re.search(r'\b(?:hasta|inicio|final|termina|dura)\b', respuesta)):
            alertas.append({'afirmacion': 0, 'tipo': 'DuracionSinExplicar',
                            'detalle': 'La pregunta pide duración y la fuente señala un límite temporal.'})
        # Para una pregunta sobre las restricciones completas de despliegue,
        # comprobar valores numéricos solo cuando ambos son restricciones
        # de distancia, no cuando uno procede de un ejemplo vecino.
        if re.search(r'\b(?:restricciones|requisitos|condiciones|colocar|desplegar)\b', q):
            distances = set(re.findall(r'\b(?:within|more than|at least|no more than)\s+(\d+)\s*(?:"|inches|\u2033)', original))
            omitidas = sorted(n for n in distances if not re.search(rf'(?<!\d){n}(?!\d)', respuesta))
            if len(distances) >= 2 and omitidas:
                alertas.append({'afirmacion': 0, 'tipo': 'DistanciaPosiblementeOmitida',
                                'detalle': 'Falta comprobar una restricción de distancia: ' + ', '.join(omitidas)})
    # Las etiquetas de función sirven para rastrear partes, pero NO prueban
    # que la respuesta sea verdadera o esté completa.
    if any('funcion' in a for a in afirmaciones):
        primero = afirmaciones[0]
        if primero.get('funcion') != 'respuesta':
            alertas.append({'afirmacion': 1, 'tipo': 'RespuestaDirectaAusente',
                            'detalle': 'La primera afirmación no responde directamente.'})
    return alertas
