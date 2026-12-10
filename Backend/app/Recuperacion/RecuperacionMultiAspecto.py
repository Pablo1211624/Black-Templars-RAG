"""Recuperación de preguntas compuestas con k final fijo y Cross-Encoder existente.

Principios: (1) separar aspectos sin cambiar el significado de la pregunta,
(2) buscar cada aspecto también con el híbrido completo (BM25+vector+reranker),
(3) usar búsqueda léxica solo como respaldo cuando hay títulos/keywords exactos,
(4) reservar cobertura por aspecto ANTES de completar las cinco fuentes.

No usa un modelo nuevo, no altera ChromaDB ni introduce respuestas precocinadas.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .ConsultasMultilingue import AmpliarConsultaLexica

_CORTE = re.compile(
    r"\s+y\s+(?=(?:qué|que|cómo|como|cuándo|cuando|cuál|cual|cuáles|cuales|"
    r"dónde|donde|por\s+qué|quién|quien|cuánt[oa]s?)\b)", re.IGNORECASE
)
_ANAFORA = re.compile(r"\b(?:esa|esta|dicha)\s+habilidad\b", re.I)
_KEYWORD = re.compile(r"\[([A-Z][A-Z0-9 _-]{2,35})\]")
_GENERALES = re.compile(r"\b(?:core rules|reglas generales|reglamento general)\b", re.I)
_GENERICOS = frozenset({"abilities", "datasheets", "enhancements", "wargear options",
                         "core rules", "army rules", "unit composition", "rules updates"})


def SepararAspectos(pregunta: str) -> list[str]:
    """Divide preguntas coordinadas, no enumeraciones normales."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError('Pregunta inválida')
    partes = [p.strip(' ¿?\t\n') for p in _CORTE.split(pregunta.strip())]
    return partes if 1 < len(partes) <= 3 and all(len(p) >= 8 for p in partes) else [pregunta.strip()]


def ConsultaLexicaAspecto(aspecto: str) -> str:
    lex = AmpliarConsultaLexica(aspecto)
    if _GENERALES.search(aspecto) and 'when' in aspecto.casefold() and 'target' in aspecto.casefold():
        lex += ' USING STRATAGEMS'
    return lex


def _normalizar(valor: str) -> str:
    t = ''.join(c for c in unicodedata.normalize('NFKD', valor.casefold())
                if not unicodedata.combining(c))
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', t).split())


def _metadata(item: dict) -> dict:
    return item.get('metadata', {}) if isinstance(item.get('metadata'), dict) else {}


def _titulo(item: dict) -> str:
    meta = _metadata(item)
    return _normalizar(str(meta.get('seccion_candidata') or meta.get('seccion') or ''))


def _puntuar(item: dict, aspecto: str, *, posicion: int,
             habilidad: str = '', generales: bool = False) -> float:
    """Pequeño bonus de precisión por encabezado; no reemplaza el reranking."""
    meta = _metadata(item)
    sec = _titulo(item)
    norm = _normalizar(aspecto)
    valor = -0.15 * posicion
    if sec and len(sec) >= 9 and sec not in _GENERICOS:
        # Compara títulos completos. Nunca puntuar por una palabra aislada.
        nombre = re.sub(r' (?:upgrade|stratagem|detachment rules)\b.*$', '', sec)
        if len(nombre) >= 9 and f' {nombre} ' in f' {norm} ':
            valor += 30
    if generales and meta.get('ambito') == 'reglas_generales':
        valor += 15
    if habilidad:
        inicio = str(item.get('texto', '')).lstrip().upper()
        if inicio.startswith(habilidad.upper()):
            valor += 25
        elif _normalizar(habilidad) in sec:
            valor += 20
    return valor


def _identificar_habilidad(item: dict) -> str:
    """Solo obtiene keywords que aparecen en la evidencia; no las infiere."""
    texto = str(item.get('texto', ''))
    # Una keyword de EFFECT es más fiable que otra mencionada en un ejemplo.
    efecto = re.search(r'\bEFFECT\s*:', texto, re.I)
    partes = [texto[efecto.start():] if efecto else '', texto]
    for parte in partes:
        m = _KEYWORD.search(parte)
        if m:
            return '[' + m.group(1) + ']'
    return ''


def _valida(item: dict, ambito: str, *, generales: bool = False) -> bool:
    if not isinstance(item, dict) or not isinstance(item.get('id'), str):
        return False
    if not isinstance(item.get('texto'), str) or not item['texto'].strip():
        return False
    meta = _metadata(item)
    if ambito == 'predeterminado' and meta.get('seleccion_predeterminada') is not True:
        return False
    if generales and meta.get('ambito') != 'reglas_generales':
        return False
    if meta.get('requiere_revision') or any(r in ('TablaPuntosNoVerificada', 'RevisionDocumentalPendiente')
                                             for r in meta.get('riesgos_preindexacion', [])):
        return False
    return True



def _titulo_mencionado(consulta: str, item: dict) -> bool:
    """Match full named rule, not incidental short words in a neighboring page."""
    nombre = _titulo(item)
    nombre = re.sub(r' (?:upgrade|stratagem|detachment rules)$', '', nombre)
    if len(nombre) < 12 or len(nombre.split()) < 2 or nombre in _GENERICOS:
        return False
    return f' {nombre} ' in f' {_normalizar(consulta)} '

class RecuperacionMultiaspecto:
    """Adaptador de buscar(consulta, ambito, k), conserva el límite k."""

    def __init__(self, base: Any):
        if not callable(getattr(base, 'buscar', None)):
            raise ValueError('El recuperador base debe implementar buscar')
        self.base = base

    def _lexicos(self, consulta: str, *, ambito: str, k: int = 40) -> list[dict]:
        lexico = getattr(self.base, 'lexico', None)
        chunks = getattr(self.base, 'chunks', None)
        if lexico is None or not callable(getattr(lexico, 'buscar', None)) or not isinstance(chunks, dict):
            return []
        encontrados = []
        for ident in lexico.buscar(ConsultaLexicaAspecto(consulta), ambito=ambito, k=k):
            c = chunks.get(ident)
            if not isinstance(c, dict):
                continue
            encontrados.append({'id': ident, 'texto': c.get('texto_original_limpio', ''),
                                'metadata': c.get('metadata', {}),
                                'procedencia_recuperacion': 'BM25_apoyo',
                                'procedencia_chunks': c.get('procedencia_chunks', [])})
        return encontrados

    def _rescatar_titulo(self, consulta: str, originales: list[dict],
                        *, ambito: str, k: int) -> list[dict]:
        """Rescue a named rule from the in-memory corpus metadata only.

        Never invent a source or bypass scope/document review. At most one
        matching title is promoted, keeping the hybrid ranking for the rest.
        Costs no Groq tokens and adds no persisted index.
        """
        chunks = getattr(self.base, 'chunks', None)
        if not isinstance(chunks, dict) or not chunks:
            return originales[:k]
        matches = []
        for ident, chunk in chunks.items():
            if not isinstance(chunk, dict):
                continue
            item = {'id': ident, 'texto': chunk.get('texto_original_limpio', ''),
                    'metadata': chunk.get('metadata', {})}
            if _valida(item, ambito) and _titulo_mencionado(consulta, item):
                matches.append(item)
        if not matches:
            return originales[:k]
        originales_por_id = {x['id']: x for x in originales}
        # Prefer ranked candidates when they already contain the named rule.
        candidatos = [originales_por_id.get(x['id'], x) for x in matches]
        candidatos.sort(key=lambda x: (
            x['id'] not in originales_por_id,
            -len(_titulo(x)), x['id']))
        mejor = candidatos[0]
        return [mejor] + [x for x in originales if x['id'] != mejor['id']][:k-1]

    def buscar(self, consulta: str, *, ambito: str = 'predeterminado', k: int = 5) -> list[dict]:
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError('k inválido')
        originales = self.base.buscar(consulta, ambito=ambito, k=k)
        # Respaldo únicamente ante vacío real del recuperador híbrido.
        # Un fallo de recall no tiene por qué producir SinEvidencia si BM25
        # ya dispone de fragmentos válidos de la misma consulta. No se fuerza
        # una fuente de otro ámbito ni se cambia el índice persistido.
        if not originales:
            originales = [item for item in self._lexicos(consulta, ambito=ambito, k=max(10, k))
                          if _valida(item, ambito)][:k]
        aspectos = SepararAspectos(consulta)
        if len(aspectos) == 1 or k < len(aspectos):
            return self._rescatar_titulo(consulta, originales, ambito=ambito, k=k)

        elegidos: list[dict] = []
        vistos: set[str] = set()
        habilidad_anterior = ''
        for indice, aspecto in enumerate(aspectos):
            generales = bool(_GENERALES.search(aspecto))
            anafora = indice > 0 and bool(_ANAFORA.search(aspecto))
            consulta_parte = aspecto + (' ' + habilidad_anterior if anafora and habilidad_anterior else '')
            # Anteriormente se elegía el primer BM25 sin Cross-Encoder.
            # Ahora el híbrido clasifica primero la consulta PARTICULAR del aspecto.
            limite_base = getattr(self.base, 'candidatos', k)
            if type(limite_base) is not int or limite_base < k:
                limite_base = k
            especificos = self.base.buscar(consulta_parte, ambito=ambito, k=min(k, limite_base))
            candidatos = especificos + self._lexicos(consulta_parte, ambito=ambito)
            unicos: list[dict] = []
            ids_locales: set[str] = set()
            for item in candidatos:
                if not _valida(item, ambito, generales=generales) or item['id'] in ids_locales:
                    continue
                ids_locales.add(item['id'])
                unicos.append(item)
            # Un título coincidente o una definición de keyword debe ganar al
            # resultado léxico general; de lo contrario se respeta el ranking.
            orden = sorted(enumerate(unicos), key=lambda x:
                           -_puntuar(x[1], aspecto, posicion=x[0],
                                     habilidad=habilidad_anterior if anafora else '',
                                     generales=generales))
            seleccionado = next((c for _, c in orden if c['id'] not in vistos), None)
            if seleccionado is None:
                continue
            vistos.add(seleccionado['id'])
            elegidos.append(seleccionado)
            if indice == 0:
                habilidad_anterior = _identificar_habilidad(seleccionado)

        # Mantener todas las fuentes adicionales según ranking de la pregunta original.
        for item in originales:
            if item['id'] not in vistos:
                vistos.add(item['id'])
                elegidos.append(item)
        return self._rescatar_titulo(consulta, elegidos[:k], ambito=ambito, k=k)

    def buscar_con_plan(self, consulta: str, *, plan: dict,
                        ambito: str = 'predeterminado', k: int = 5) -> list[dict]:
        """Busca consulta original + alternativas seguras sin superar k final.

        El plan puede provenir del mismo Groq, pero NO tiene autoridad sobre
        las fuentes. Se filtra con los metadatos originales y se reranquea
        mediante el recuperador existente. Las búsquedas originales prevalecen
        cuando el plan no aporta resultados.
        """
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError('k inválido')
        if not isinstance(plan, dict) or plan.get('pregunta_original') != consulta:
            raise ValueError('Plan inválido o de otra pregunta')
        aspectos = plan.get('aspectos')
        if not isinstance(aspectos, list) or not 1 <= len(aspectos) <= 3:
            raise ValueError('Aspectos del plan inválidos')
        base = self.buscar(consulta, ambito=ambito, k=k)
        if plan.get('origen') != 'groq':
            return base
        # Máximo seis búsquedas extra en preguntas complejas; no se amplía k.
        seleccionados, vistos = [], set()
        for aspecto in aspectos:
            if not isinstance(aspecto, dict) or not isinstance(aspecto.get('consulta'), str):
                continue
            consultas = [aspecto['consulta']] + list(aspecto.get('alternativas', []))[:1]
            candidatos = []
            for pregunta_parte in consultas:
                if not isinstance(pregunta_parte, str) or not pregunta_parte.strip():
                    continue
                candidatos.extend(self.base.buscar(pregunta_parte, ambito=ambito, k=min(k, getattr(self.base, "candidatos", k))))
            for item in candidatos:
                if _valida(item, ambito) and item['id'] not in vistos:
                    # Garantiza cobertura mínima de cada parte, sin imponer un
                    # título aislado sobre la calidad del Cross-Encoder.
                    seleccionados.append(item)
                    vistos.add(item['id'])
                    break
        for item in base:
            if item['id'] not in vistos:
                seleccionados.append(item)
                vistos.add(item['id'])
        return seleccionados[:k]
