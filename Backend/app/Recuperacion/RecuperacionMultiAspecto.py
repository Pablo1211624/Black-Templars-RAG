"""Selección diversificada para preguntas compuestas, sin segundo modelo.

Una pregunta con dos interrogantes separados por «y qué / y cómo / y cuándo»
se busca también por partes. Se reserva evidencia léxica de cada parte y
el resto se rellena con la clasificación híbrida normal. No genera respuestas.

Desde AsistenteRAG se activa con --multiaspecto. No altera el índice.
"""
from __future__ import annotations

import re
from typing import Any

from .ConsultasMultilingue import AmpliarConsultaLexica

_CORTE = re.compile(r"\s+y\s+(?=(?:qué|que|cómo|como|cuándo|cuando|cuál|cual|cuáles|cuales|dónde|donde|por\s+qué|quién|quien|cuánt[oa]s?)\b)", re.IGNORECASE)


def SepararAspectos(pregunta: str) -> list[str]:
    """Solo divide la coordinación de dos *preguntas*, no listas de unidades."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError('Pregunta inválida')
    partes = [_p.strip(' ¿?\t\n') for _p in _CORTE.split(pregunta.strip())]
    return partes if 1 < len(partes) <= 3 and all(len(p) >= 8 for p in partes) else [pregunta.strip()]


def ConsultaLexicaAspecto(aspecto: str) -> str:
    """Amplía con el nombre de una sección, nunca con una respuesta precocinada."""
    lex = AmpliarConsultaLexica(aspecto)
    texto = aspecto.casefold()
    if ('when' in texto and 'target' in texto and
            ('reglas generales' in texto or 'core rules' in texto)):
        lex += ' USING STRATAGEMS'
    return lex


class RecuperacionMultiaspecto:
    """Adaptador de la interfaz buscar(consulta, ambito, k) del recuperador."""

    def __init__(self, base: Any):
        if not callable(getattr(base, 'buscar', None)):
            raise ValueError('El recuperador base debe implementar buscar')
        self.base = base

    def buscar(self, consulta: str, *, ambito: str = 'predeterminado', k: int = 5) -> list[dict]:
        aspectos = SepararAspectos(consulta)
        originales = self.base.buscar(consulta, ambito=ambito, k=k)
        if len(aspectos) == 1 or k < len(aspectos):
            return originales
        # BM25 está disponible en el híbrido; no se requiere otro modelo ni otro índice.
        lexico = getattr(self.base, 'lexico', None)
        chunks = getattr(self.base, 'chunks', None)
        if lexico is None or not isinstance(chunks, dict):
            return originales

        elegidos = []
        ids = set()
        habilidad_anterior = ''
        for indice, parte in enumerate(aspectos):
            # Cuando la segunda parte dice «esa habilidad», resolver la
            # referencia usando SOLO el fragmento recuperado en la primera.
            # Ej.: una estratagema concede [PRECISION] y la segunda parte
            # pregunta qué hace esa habilidad según las reglas generales.
            anafora = bool(re.search(r'\b(?:esa|esta|dicha)\s+habilidad\b', parte, re.I))
            consulta_lexica = ConsultaLexicaAspecto(parte)
            if indice > 0 and anafora and habilidad_anterior:
                consulta_lexica += ' ' + habilidad_anterior
            candidatos = lexico.buscar(consulta_lexica, ambito=ambito, k=50)
            preferir_generales = ('reglas generales' in parte.casefold() or 'core rules' in parte.casefold())
            # Si se preguntó específicamente por reglas generales, reservar una
            # fuente de ese ámbito y no cualquier estratagema de otra facción.
            if preferir_generales:
                candidatos = [i for i in candidatos if i in chunks and
                              chunks[i]['metadata'].get('ambito') == 'reglas_generales']
                if habilidad_anterior and anafora:
                    # Preferimos la DEFINICIÓN de la keyword y no otra regla
                    # que se limite a mencionar esa misma keyword.
                    candidatos.sort(key=lambda i: not chunks[i]['texto_original_limpio']
                                    .lstrip().upper().startswith(habilidad_anterior.upper()))
            for ident in candidatos:
                if ident not in chunks or ident in ids:
                    continue
                c = chunks[ident]
                m = c['metadata']
                if ambito == 'predeterminado' and m.get('seleccion_predeterminada') is not True:
                    continue
                if m.get('requiere_revision') or any(x in ('TablaPuntosNoVerificada', 'RevisionDocumentalPendiente')
                                                    for x in m.get('riesgos_preindexacion', [])):
                    continue
                if not c.get('texto_original_limpio', '').strip():
                    continue
                elegido = next((x for x in originales if x['id'] == ident), None)
                if elegido is None:
                    elegido = {'id': ident, 'texto': c['texto_original_limpio'],
                               'metadata': m, 'procedencia_chunks': c.get('procedencia_chunks', []),
                               'procedencia_recuperacion': 'BM25_aspecto'}
                elegidos.append(elegido)
                ids.add(ident)
                if indice == 0:
                    # Keyword encontrada en el texto REAL, no generada por LLM.
                    # Se usa como término de búsqueda, jamás como respuesta.
                    match = re.search(r'\[([A-Z][A-Z0-9 _-]{2,35})\]',
                                      c['texto_original_limpio'])
                    if match:
                        habilidad_anterior = '[' + match.group(1) + ']'
                break
        for original in originales:
            if original['id'] not in ids:
                elegidos.append(original)
                ids.add(original['id'])
        return elegidos[:k]
