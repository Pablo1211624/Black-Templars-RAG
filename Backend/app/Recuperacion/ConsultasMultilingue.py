"""Puente léxico ES→EN para recuperar reglas inglesas con preguntas españolas.

No traduce documentos, no consulta APIs ni modifica embeddings/ChromaDB.
Solo amplía las palabras de búsqueda de BM25 con equivalencias generales
español/inglés. No reemplaza a un traductor: medir recall antes y después.
"""
from __future__ import annotations

import re
import unicodedata

# Glosario de conceptos reutilizables, no excepciones para unidades concretas.
# Usar formas singulares para coincidir con términos de las reglas en inglés.
_EQUIVALENCIAS: dict[str, str] = {
    'cuanto': 'how many', 'cuantos': 'how many', 'cuanta': 'how many',
    'cuantas': 'how many', 'cantidad': 'number', 'numero': 'number',
    'maximo': 'maximum', 'maxima': 'maximum', 'limite': 'limit',
    'permitido': 'allowed', 'permitidos': 'allowed',
    'puedo': 'can', 'puede': 'can', 'pueden': 'can', 'podria': 'can',
    'incluir': 'include', 'incluyo': 'include', 'incluye': 'include',
    'incluidos': 'include', 'agregar': 'add', 'añadir': 'add',
    'ejercito': 'army', 'ejercitos': 'army', 'lista': 'army list',
    'campeon': 'champion', 'campeones': 'champion',
    'emperador': 'emperor',
    'unidad': 'unit', 'unidades': 'unit',
    'modelo': 'model', 'modelos': 'model',
    'miniatura': 'model', 'miniaturas': 'model',
    'personaje': 'character', 'personajes': 'character',
    'heroe': 'hero', 'heroes': 'hero',
    'marines': 'marines',
    'regla': 'rule', 'reglas': 'rules',
    'habilidad': 'ability', 'habilidades': 'abilities',
    'destacamento': 'detachment', 'destacamentos': 'detachment',
    'estratagema': 'stratagem', 'estratagemas': 'stratagem',
    'voto': 'vow', 'votos': 'vow',
    'objetivo': 'objective target', 'objetivos': 'objective target',
    'puntos': 'points', 'puntaje': 'points',
    'ataque': 'attack', 'ataques': 'attacks',
    'fuerza': 'strength', 'salvacion': 'save',
    'herida': 'wound', 'heridas': 'wounds',
    'mortal': 'mortal', 'mortales': 'mortal',
    'combate': 'fight melee', 'pelea': 'fight',
    'arma': 'weapon', 'armas': 'weapons',
    'escoger': 'select', 'escoge': 'select', 'seleccionar': 'select',
    'selecciona': 'select', 'elegir': 'select',
    'caracteristica': 'characteristic', 'caracteristicas': 'characteristic',
    'trabada': 'engaged', 'trabadas': 'engaged', 'trabado': 'engaged', 'trabados': 'engaged',
    'disparo': 'shooting', 'disparos': 'shooting', 'disparar': 'shoot',
    'carga': 'charge', 'cargas': 'charge', 'cargar': 'charge',
    'movimiento': 'movement', 'mover': 'move',
    'fase': 'phase', 'fases': 'phase',
    'turno': 'turn', 'turnos': 'turn',
    'ronda': 'round', 'rondas': 'round',
    'vehiculo': 'vehicle', 'vehiculos': 'vehicle',
    'monstruo': 'monster', 'monstruos': 'monster',
    'psiquico': 'psyker', 'psiquicos': 'psyker',
    'repetir': 're-roll', 'repeticion': 're-roll',
    'tirada': 'roll', 'tiradas': 'roll',
    'enemigo': 'enemy', 'enemigos': 'enemy', 'enemiga': 'enemy', 'enemigas': 'enemy',
    'amigo': 'friendly', 'aliado': 'friendly',
    'capellan': 'chaplain', 'capellanes': 'chaplain',
}

# No basarse solo en palabras como "en", "de" o "la": también figuran
# en nombres propios y podrían alterar consultas originales en inglés.
_MARCADORES_ES = {
    'cuanto', 'cuantos', 'cuanta', 'cuantas', 'puedo', 'puede', 'pueden',
    'ejercito', 'ejercitos', 'regla', 'reglas', 'habilidades', 'estratagema',
    'estratagemas', 'unidades', 'heridas', 'como', 'cuales', 'que',
    'maximo', 'permitidos', 'enemigos', 'turnos', 'movimiento', 'disparo',
    'cuándo', 'donde', 'tengo', 'podria', 'puntos', 'destacamento',
    'arma', 'armas', 'escoger', 'seleccionar', 'caracteristica',
}


def _palabras_normalizadas(texto: str) -> list[str]:
    texto = unicodedata.normalize('NFKD', texto.casefold())
    texto = ''.join(c for c in texto if not unicodedata.combining(c))
    return re.findall(r'[a-z0-9]+', texto)


def AmpliarConsultaLexica(consulta: str) -> str:
    """Añade términos ingleses al BM25 si la consulta parece estar en español.

    Devuelve intactas las preguntas inglesas. Conservar consulta original
    mantiene nombres propios (p. ej. 'Sword Brethren') sin traducirlos.
    """
    if not isinstance(consulta, str) or not consulta.strip():
        raise ValueError('Consulta léxica inválida')
    palabras = _palabras_normalizadas(consulta)
    if '¿' not in consulta and '¡' not in consulta and not (set(palabras) & _MARCADORES_ES):
        return consulta

    contexto_ejercito = bool(set(palabras) & {'ejercito', 'ejercitos', 'lista'})
    # 'Objetivo' en español puede ser un marcador de misión (objective) o
    # una unidad seleccionada como blanco (target). El contexto decide.
    contexto_blanco = bool(set(palabras) & {
        'arma', 'armas', 'ataque', 'ataques', 'seleccionar', 'escoger',
        'disparo', 'disparos', 'disparar', 'atacar',
    })
    contexto_marcador = bool(set(palabras) & {
        'marcador', 'marcadores', 'capturar', 'control', 'controlar',
        'puntuar', 'puntuacion',
    })
    traducidas: list[str] = []
    for p in palabras:
        if p in ('tener', 'llevar'):
            traducidas.append('include' if contexto_ejercito else 'have')
        elif p in ('objetivo', 'objetivos'):
            if contexto_blanco and not contexto_marcador:
                traducidas.append('target')
            elif contexto_marcador and not contexto_blanco:
                traducidas.append('objective')
            else:
                traducidas.extend(('objective', 'target'))
        elif p in _EQUIVALENCIAS:
            traducidas.extend(_EQUIVALENCIAS[p].split())
    # Característica A (Attacks): traducción del concepto técnico, no del número.
    # Es aplicable a cualquier pregunta sobre el perfil A=1, A=2, etc.
    if re.search(r'(?<![\w])a\s*=\s*\d+\b', consulta, re.I) and \
            set(palabras) & {'arma', 'armas', 'combate', 'ataque', 'ataques'}:
        traducidas.append('characteristic')
    if not traducidas:
        return consulta
    return consulta + ' ' + ' '.join(traducidas)
