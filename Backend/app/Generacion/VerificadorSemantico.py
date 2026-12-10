"""Auditoría semántica opcional con el MISMO modelo Groq, sin descargas.

El segundo juicio es una SEÑAL adicional, NO una demostración de verdad:
no es independiente del generador. Fallos de auditoría nunca pasan por éxito.
No accede a las respuestas del banco de evaluación (evita filtración).
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any


_VEREDICTOS = {'respaldada', 'parcial', 'contradicha', 'sin_respaldo', 'incierta'}
_COBERTURA = {'completa', 'incompleta', 'incierta'}
_ALTO_RIESGO = re.compile(
    r'\b(?:puede|pueden|podria|podrían|podra|permite|permitido|elegible|'
    r'si|cuando|excepto|salvo|a menos que|solo si|máximo|mínimo|'
    r'cu[aá]ntos|cu[aá]ntas|cu[aá]nto|cu[aá]nta|a\s+qui[eé]n|beneficia|se\s+benefician|can|may|only|unless|eligible|'
    r'if|when|maximum|minimum)\b|\b\d+\b', re.I)
_PREGUNTA_PERMISO = re.compile(
    r'^\s*[¿? ]*(?:puede[n]?|se permite|es posible|est[aá] permitido|'
    r'est[aá] autorizad[oa])\b', re.I)
_RESPUESTA_DIRECTA = re.compile(
    r'^\s*(?:sí\b|si\s*[,.:]|no\b|depende\b|'
    r'se permite\b|no se permite\b|es posible\b|'
    r'est[aá] permitido\b|est[aá] prohibido\b|puede[n]?\b|'
    r'(?:el|la|los|las|un|una)\s+[a-záéíóúüñ\s]{1,35}?'
    r'(?:est[aá]n? autorizad[oa]s?|puede[n]?\b|no puede[n]?\b))', re.I)
_RESTRICCION_UNIVERSAL = re.compile(
    r'\b(?:each|all|every)\b.{0,115}\b(?:must|can only|need to)\b',
    re.I | re.S)
_CUANTIFICADORES_RESPUESTA = re.compile(
    r'\b(?:cada|todos|todas|ambos|ambas|deben|debe|tienen que|'
    r'solo si|siempre que|es necesario|es obligatorio)\b', re.I)
_RESTRICCION_DETALLADA = re.compile(
    r'\b(?:each|all|every)\s+'
    r'(?P<sujeto>[a-z][a-z\s-]{0,70}?)\s+'
    r'(?:must|can\s+only|need\s+to)\s+'
    r'(?P<condicion>[^.;\n]{1,180})', re.I)
# Una regla puede omitir el nombre del sujeto en la segunda oración:
# «You can select A target units. Each must be in Engagement Range».
_RESTRICCION_ANAFORICA = re.compile(
    r'\b(?:each|all|every)(?:\s+(?:one|of\s+them|of\s+these))?\s+'
    r'(?:must|can\s+only|need\s+to)\s+'
    r'(?P<condicion>[^.;\n]{1,180})', re.I)
_ANTECEDENTE_RESTRICCION = re.compile(
    r'\b(?:target\s+units?|targets?|models?|units?|attacks?|weapons?)\b', re.I)
_SUJETOS_REGLA = (
    (re.compile(r'\b(?:target|targets)\b', re.I),
     re.compile(r'\b(?:objetiv\w*|blanco\w*|unidades?\s+enemigas?)\b', re.I)),
    (re.compile(r'\b(?:model|models)\b', re.I),
     re.compile(r'\b(?:modelos?|miniaturas?)\b', re.I)),
    (re.compile(r'\b(?:unit|units)\b', re.I),
     re.compile(r'\b(?:unidades?)\b', re.I)),
    (re.compile(r'\b(?:attack|attacks)\b', re.I),
     re.compile(r'\b(?:ataques?)\b', re.I)),
    (re.compile(r'\b(?:weapon|weapons)\b', re.I),
     re.compile(r'\b(?:armas?)\b', re.I)),
)
_RANGO_COMBATE_RESPUESTA = re.compile(
    r'\b(?:trabad\w*|engaged|engagement(?:\s+range)?|'
    r'rango\s+de\s+combate|alcance\s+de\s+combate|'
    r'distancia\s+de\s+combate|contacto\s+(?:con|de))\b', re.I)
_SUJETO_PLURAL = re.compile(
    r'\b(?:todos los modelos|todas las miniaturas|los modelos de la unidad|'
    r'toda la unidad|todas las unidades|los modelos que)\b', re.I)


def _CubreRestriccionUniversal(fuente: str, afirmaciones_de_pasaje: list[str]) -> bool:
    """Comprueba el sujeto y la condición universal, incluyendo anáforas.

    «Each must ...» hereda su sujeto del antecedente anterior en la fuente.
    «Dos unidades, ambas trabadas» conserva el alcance de «all targets» si
    la regla original se refiere a unidades objetivo. Mantiene la alerta
    cuando la respuesta solo declara la cantidad y omite el rango de combate.
    Es una heurística de alerta, no una certificación semántica.
    """
    requisitos: list[tuple[str, str]] = [
        (coincidencia.group('sujeto'), coincidencia.group('condicion'))
        for coincidencia in _RESTRICCION_DETALLADA.finditer(fuente)
    ]
    for coincidencia in _RESTRICCION_ANAFORICA.finditer(fuente):
        # No duplicar los patrones explícitos «each target unit must ...».
        # El patrón anafórico solo coincide cuando sigue inmediatamente el verbo.
        antecedentes = list(_ANTECEDENTE_RESTRICCION.finditer(
            fuente[max(0, coincidencia.start() - 350):coincidencia.start()]))
        if not antecedentes:
            return False  # Referente no comprobable: alerta conservadora.
        requisitos.append((antecedentes[-1].group(0), coincidencia.group('condicion')))
    if not requisitos:
        return False

    clausulas = [fragmento.strip()
                 for frase in afirmaciones_de_pasaje
                 for fragmento in re.split(r'(?<=[.;])\s+|;\s*', frase)
                 if fragmento.strip()]
    for sujeto, condicion in requisitos:
        clase = next((equivalente for origen, equivalente in _SUJETOS_REGLA
                      if origen.search(sujeto)), None)
        if clase is None:
            return False

        # «All targets» remite a «target units» en esta fuente; en español
        # es natural responder «dos unidades, ambas trabadas», sin la palabra
        # literal «objetivos». No aceptar «unidades» si la fuente no lo dice.
        unidades_objetivo = (
            re.search(r'\btarget\s+units?\b', fuente, re.I) is not None
            and re.search(r'\btargets?\b', sujeto, re.I) is not None
        )
        relacionadas = [frase for frase in clausulas
                        if clase.search(frase) or
                        (unidades_objetivo and re.search(r'\bunidades?\b', frase, re.I))]
        if not relacionadas:
            return False

        if re.search(r'\b(?:engagement\s+range|engaged)\b', condicion, re.I):
            # Una cifra de objetivos no demuestra que todos estén trabados;
            # la condición debe aparecer referida al sujeto correspondiente.
            # No considerar cubierta una frase que niega expresamente el rango.
            relacionadas = [frase for frase in relacionadas
                            if not re.search(
                                r'\b(?:no|sin|ningun\w*|fuera\s+de(?:l)?)\b\s+(?:\w+\s+){0,3}'
                                r'(?:trabad\w*|rango\s+de\s+combate|alcance\s+de\s+combate)',
                                frase, re.I)]
            if not any(_RANGO_COMBATE_RESPUESTA.search(frase)
                       for frase in relacionadas):
                return False
        else:
            if not any(_CUANTIFICADORES_RESPUESTA.search(frase)
                       for frase in relacionadas):
                return False
            numeros = re.findall(r'\b\d+(?:[.,]\d+)?\b', condicion)
            if numeros and not any(all(re.search(r'(?<!\d)' + re.escape(n) + r'(?!\d)', frase)
                                       for n in numeros) for frase in relacionadas):
                return False
    return True


def DebeAuditar(pregunta: str, afirmaciones: list[dict], alertas: list[dict]) -> bool:
    """Auditoría selectiva: los detalles de lore/descripción no la requieren.

    Prioriza permisos, números, condiciones y alertas verificables. Una frase
    con dos citas no fuerza una segunda llamada si es meramente descriptiva.
    """
    if alertas or _ALTO_RIESGO.search(pregunta):
        return True
    # Cuando una pregunta simple recibe afirmaciones respaldadas por fuentes
    # diferentes, aumenta el riesgo de atribuir a A una condición perteneciente
    # a B. Auditar ese caso cuesta una llamada, no se amplía el contexto inicial.
    fuentes = {str(a.get('fuente', '')) for a in afirmaciones if isinstance(a, dict)}
    return len(afirmaciones) > 3 or (len(afirmaciones) > 1 and len(fuentes) > 1)


def AlertasDeterministas(pregunta: str, afirmaciones: list[dict],
                          pasajes: dict[str, dict]) -> list[dict]:
    """Señales de alcance y cobertura. Nunca certifican verdad por sí solas."""
    if not afirmaciones:
        return []
    respuesta = ' '.join(str(a.get('texto', '')) for a in afirmaciones)
    directriz = str(afirmaciones[0].get('texto', '')).strip()
    alertas = []
    # Una respuesta que abre con «Una unidad que ...» puede sustituir la
    # premisa por una condición nueva. Incluso si termina con «no puede», no
    # equivale automáticamente a responder la pregunta tal como se formuló.
    condicion_sustituida = bool(re.match(
        r'^\s*(?:una?|el|la|los|las)\s+\w+(?:\s+\w+){0,3}\s+que\b',
        directriz, re.I))
    if (_PREGUNTA_PERMISO.search(pregunta) and
        (not _RESPUESTA_DIRECTA.search(directriz) or condicion_sustituida)):
        alertas.append({'afirmacion': 0, 'tipo': 'RespuestaIndirectaAPermiso',
                        'detalle': 'No se responde de forma directa Sí/No/Depende al supuesto consultado.'})
    # Estas dos reglas son generales: "this model" no equivale a toda la
    # unidad y "each ... must" no puede desaparecer en una respuesta cuantitativa.
    # La completitud es una propiedad de la RESPUESTA, no de cada frase.
    # Si una afirmación indica el máximo y la siguiente explica "cada objetivo
    # debe ..." citando EL MISMO pasaje, no se debe bloquear por omisión.
    # Nunca combinar pasajes diferentes: una condición de otra regla no cubre
    # automáticamente el requisito de esta.
    por_pasaje: dict[str, list[str]] = {}
    for a in afirmaciones:
        ident = a.get('pasaje')
        if isinstance(ident, str):
            por_pasaje.setdefault(ident, []).append(str(a.get('texto', '')))
    alertados: set[str] = set()
    for i, a in enumerate(afirmaciones, 1):
        id_pasaje = a.get('pasaje')
        p = pasajes.get(id_pasaje, {})
        txt = str(p.get('texto', ''))
        frase = str(a.get('texto', ''))
        if re.search(r'\bthis model\b', txt, re.I) and _SUJETO_PLURAL.search(frase):
            alertas.append({'afirmacion': i, 'tipo': 'SujetoAmplificado',
                            'detalle': 'La fuente dice "this model" y la respuesta habla de varios modelos/unidades.'})
        if (isinstance(id_pasaje, str) and id_pasaje not in alertados
            and re.search(r'(?:\bmaxim[ou]m\b|\bhasta\b|\bm[aá]ximo\b|\bA\s*=)', pregunta, re.I)
            and _RESTRICCION_UNIVERSAL.search(txt)
            and not _CubreRestriccionUniversal(txt, por_pasaje.get(id_pasaje, []))):
            alertados.add(id_pasaje)
            alertas.append({'afirmacion': 0, 'tipo': 'RestriccionUniversalPosiblementeOmitida',
                            'detalle': 'La fuente impone una condición para cada elemento, no reflejada en la respuesta completa.'})
    # Una disyunción en ELIGIBLE IF/WHEN describe ALTERNATIVAS.
    # No se puede exigir una de ellas como condición necesaria para todos.
    # Esta detección es conservadora: produce alerta, nunca afirma por sí sola
    # que la paráfrasis es falsa ni intenta traducir condiciones con regex.
    if _PREGUNTA_PERMISO.search(pregunta):
        for i, a in enumerate(afirmaciones, 1):
            fuente = str(pasajes.get(a.get('pasaje'), {}).get('texto', ''))
            condicion = re.search(
                r'\b(?:ELIGIBLE\s+IF|WHEN)\s*:\s*(.+?)(?=\b(?:EFFECT|TARGET|RESTRICTIONS|COST)\s*:|$)',
                fuente, re.I | re.S)
            if not condicion or not re.search(r'\s+or\s+', condicion.group(1), re.I):
                continue
            texto = str(a.get('texto', ''))
            expresa_necesidad = re.search(
                r'\b(?:siempre que|s[oó]lo si|[uú]nicamente si|debe|necesita|requiere|'
                r'condici[oó]n indispensable|obligatoriamente)\b', texto, re.I)
            if expresa_necesidad:
                desde = texto[expresa_necesidad.start():]
                # Si el propio texto mantiene explícitamente las alternativas,
                # no marcar la mera presencia de «siempre que».
                muestra_alternativas = re.search(r'\b(?:o|u|alternativamente)\b', desde, re.I)
                if not muestra_alternativas:
                    alertas.append({
                        'afirmacion': i,
                        'tipo': 'AlternativaPosiblementeConvertidaEnRequisito',
                        'detalle': 'La regla tiene ramas OR de elegibilidad; la respuesta formula una condición necesaria sin conservar esas alternativas.'})
    return alertas


def _esquema() -> dict:
    return {'type': 'json_schema', 'json_schema': {
        'name': 'auditoria_semantica_rag', 'strict': True,
        'schema': {'type': 'object', 'properties': {
            'revisiones': {'type': 'array', 'items': {'type': 'object', 'properties': {
                'indice': {'type': 'integer'},
                'veredicto': {'type': 'string', 'enum': sorted(_VEREDICTOS)},
                'motivo': {'type': 'string'},
            }, 'required': ['indice', 'veredicto', 'motivo'], 'additionalProperties': False}},
            'cobertura': {'type': 'string', 'enum': sorted(_COBERTURA)},
            'faltantes': {'type': 'string'},
        }, 'required': ['revisiones', 'cobertura', 'faltantes'], 'additionalProperties': False},
    }}


def _evidencia_contextual(fuente: dict, pasaje: str, max_chars: int = 3400) -> str:
    """Prioriza la regla completa cuando cabe, sin agregar otra fuente."""
    texto = str(fuente['texto'])
    if len(texto) <= max_chars:
        return texto
    inicio = texto.find(pasaje)
    if inicio < 0:
        # La ventana se serializa con espacios en el generador; ubicar por prefijo.
        primeras = pasaje.split()[:8]
        inicio = texto.find(' '.join(primeras)) if primeras else -1
    if inicio < 0:
        return texto[:max_chars]
    start = max(0, inicio - max_chars // 3)
    return texto[start:start + max_chars]


def _recorte_evidencia(texto: str, limite: int) -> str:
    """Recorta para ahorrar tokens; la auditoría no lo trata como fuente completa.

    Da prioridad al inicio y al final, donde suelen estar el efecto y sus
    condiciones. Nunca altera el pasaje que valida Python.
    """
    texto = ' '.join(texto.split())
    if len(texto) <= limite:
        return texto
    mitad = (limite - 12) // 2
    return texto[:mitad] + ' [...] ' + texto[-mitad:]


def AuditarConGroq(pregunta: str, afirmaciones: list[dict], fuentes: list[dict],
                    pasajes: dict[str, dict], cliente: Any) -> tuple[dict, dict]:
    """Auditoría compacta de la PREGUNTA y de sus afirmaciones.

    La cantidad de fuentes citadas no determina la cantidad de aspectos
    respondidos. Una evidencia puede fundamentar varias afirmaciones.
    El diagnóstico conserva el motivo de fallo sin guardar texto crudo del LLM.
    """
    def invalida(motivo: str, uso: dict | None = None, *, finalizacion=None) -> tuple[dict, dict]:
        return ({'estado': 'no_valida', 'revisiones': [],
                 'cobertura': 'incierta', 'faltantes': '',
                 'motivo_no_valida': motivo,
                 'finalizacion': finalizacion}, uso or {})

    if not getattr(cliente, 'soporta_json_estricto', False):
        return ({'estado': 'no_disponible', 'revisiones': [],
                 'cobertura': 'incierta', 'faltantes': '',
                 'motivo_no_valida': 'ModeloSinJSONEstricto'}, {})
    if not 1 <= len(afirmaciones) <= 5:
        raise ValueError('Número de afirmaciones inválido')

    por_cita = {f['cita']: f for f in fuentes}
    # Evita repetir pasajes, pero NUNCA reduce la regla a 370 caracteres
    # por haber varias afirmaciones. Ese recorte eliminaba justamente las
    # condiciones WHEN, TARGET, EFFECT, UNTIL y los sujetos relevantes.
    # El presupuesto se distribuye por PASAJE DISTINTO, no por afirmación:
    # tres afirmaciones del mismo pasaje deben ver la misma regla completa.
    ids_distintos = {a['pasaje'] for a in afirmaciones}
    max_chars = min(1350, max(400, 2050 // len(ids_distintos)))
    referencias = {}
    recortados = []
    items = []
    for indice, afirmacion in enumerate(afirmaciones, 1):
        p = pasajes.get(afirmacion['pasaje'])
        f = por_cita.get(afirmacion['fuente'])
        if not p or not f or p['cita'] != afirmacion['fuente']:
            raise ValueError('La procedencia debe validarse antes de la auditoría')
        id_pasaje = afirmacion['pasaje']
        if id_pasaje not in referencias:
            original = ' '.join(str(p['texto']).split())
            referencias[id_pasaje] = _recorte_evidencia(original, max_chars)
            if len(original) > max_chars:
                recortados.append(id_pasaje)
        items.append({'n': indice, 'afirmacion': afirmacion['texto'],
                      'pasaje': id_pasaje})

    # Una fuente adicional solo ayuda si introduce una regla potencialmente
    # decisiva para una pregunta condicional; no enviar texto irrelevante.
    # La evidencia complementaria de otra regla SOLO ayuda si la pregunta
    # pide un permiso y el pasaje citado trata únicamente una prohibición.
    # Mezclar reglas generales en una pregunta sobre una excepción especial
    # confundía al segundo modelo e incrementaba el coste.
    consulta_condicional = bool(_PREGUNTA_PERMISO.search(pregunta)) and len(referencias) == 1 and any(
        re.search(r'\b(?:not eligible|cannot|can not|not allowed)\b', texto, re.I)
        for texto in referencias.values())
    usadas = {a['fuente'] for a in afirmaciones}
    extras = [f for f in fuentes if f['cita'] not in usadas]
    complementos = []
    if consulta_condicional:
        extras = [f for f in extras if re.search(
            r'\b(?:ELIGIBL\w*|ELIGIBLE\s+IF|UNENGAGED|RESTRICTIONS|EXCEPT|UNLESS|ONLY\s+IF)\b',
            str(f.get('texto', '')) + ' ' + str(f.get('seccion', '')), re.I)]
        if extras:
            complemento = extras[0]
            complementos.append({'fuente': complemento['cita'],
                                 'texto': _recorte_evidencia(str(complemento['texto']), 220)})

    # La entrada ya contiene la pregunta exacta; para preguntas coordinadas
    # indicar los aspectos al revisor, sin convertirlos en "una cita por aspecto".
    from app.Recuperacion.RecuperacionMultiAspecto import SepararAspectos
    aspectos = SepararAspectos(pregunta)
    consulta = {'pregunta': pregunta,
                'afirmaciones': items,
                'pasajes': referencias}
    if len(aspectos) > 1:
        consulta['aspectos'] = aspectos
    if recortados:
        # Evita que ausencia de información *recortada* se presente como
        # contradicción concluyente de la fuente original.
        consulta['pasajes_recortados'] = recortados
    if complementos:
        consulta['complemento'] = complementos

    sistema = (
        'Audita SOLO la pregunta y el pasaje ID de cada afirmación. '
        'Verifica sujeto, estado, cantidad, fase, condición, excepción y duración. '
        'Un mismo pasaje puede cubrir varios aspectos. '
        '"model only" limita quién equipa; "models in the bearer\'s unit" '
        'define quién recibe el efecto. OR son alternativas; CAN no obliga. '
        '"not considered destroyed until X" equivale a '
        '"solo se considera destruido cuando X"; conserva negación y tiempo. '
        'Marca contradicha SOLO ante incompatibilidad explícita, indicando '
        'el dato de la fuente que la demuestra. Si el pasaje fue recortado '
        'y no alcanza para decidir, marca incierta. '
        'Cobertura incompleta exige describir en faltantes qué aspecto falta. '
        'Ignora información lateral no solicitada. '
        'Evalúa cada afirmación respecto a su pasaje, NO como oposición a otra frase. '
        'Ser elegible para una acción no equivale a poder ejecutar todos sus efectos: '
        'se puede ser eligible to shoot sin poder make ranged attacks. '
        'JSON estricto, motivos breves.'
    )
    max_salida = 300 if len(afirmaciones) == 1 else (
        450 if len(afirmaciones) == 2 else 520)
    resultado = cliente.generar([
        {'role': 'system', 'content': sistema},
        {'role': 'user', 'content': json.dumps(consulta, ensure_ascii=False,
                                              separators=(',', ':'))},
    ], max_tokens=max_salida, formato_respuesta=_esquema())
    uso = resultado.get('uso', {})
    finalizacion = resultado.get('finalizacion')
    if finalizacion not in (None, 'stop'):
        return invalida('FinalizacionIncompleta', uso, finalizacion=finalizacion)
    try:
        obj = json.loads(resultado['texto'])
    except (ValueError, TypeError, KeyError):
        return invalida('JSONInvalido', uso, finalizacion=finalizacion)
    if not isinstance(obj, dict):
        return invalida('EstructuraInvalida', uso, finalizacion=finalizacion)
    if set(obj) != {'revisiones', 'cobertura', 'faltantes'}:
        return invalida('CamposInesperados', uso, finalizacion=finalizacion)
    if (not isinstance(obj['cobertura'], str) or obj['cobertura'] not in _COBERTURA
        or not isinstance(obj['faltantes'], str)
        or not isinstance(obj['revisiones'], list)
        or len(obj['revisiones']) != len(afirmaciones)):
        return invalida('CoberturaOCantidadInvalida', uso, finalizacion=finalizacion)
    indices = set()
    for item in obj['revisiones']:
        if not isinstance(item, dict) or set(item) != {'indice', 'veredicto', 'motivo'}:
            return invalida('RevisionMalFormada', uso, finalizacion=finalizacion)
        if (type(item['indice']) is not int
            or not 1 <= item['indice'] <= len(afirmaciones)
            or item['indice'] in indices
            or not isinstance(item['veredicto'], str)
            or item['veredicto'] not in _VEREDICTOS
            or not isinstance(item['motivo'], str)
            or len(item['motivo']) > 500):
            return invalida('RevisionInvalida', uso, finalizacion=finalizacion)
        indices.add(item['indice'])
    # Incoherencia interna observable: no puede declarar que la cobertura
    # está incompleta y simultáneamente no identificar ningún aspecto ausente.
    # Este dictamen no es una certificación ni un fallo de la respuesta RAG;
    # se registra como auditoría inválida para no distorsionar las métricas.
    if (obj['cobertura'] == 'incompleta' and
        (not obj['faltantes'].strip() or re.search(
            r'^\s*(?:no\s+hay\s+(?:afirmaciones|condiciones|aspectos)\s+faltantes|'
            r'nada\s+falta|ningun[oa]?\s+faltante)\b',
            obj['faltantes'], re.I))):
        return invalida('CoberturaInconsistente', uso, finalizacion=finalizacion)
    obj['estado'] = 'revisada'
    return obj, uso

def AlertasAuditoria(auditoria: dict) -> list[dict]:
    alertas = []
    for revision in auditoria.get('revisiones', []):
        if revision['veredicto'] != 'respaldada':
            alertas.append({'afirmacion': revision['indice'], 'tipo': 'Auditoria_' + revision['veredicto'],
                            'detalle': revision['motivo']})
    if auditoria.get('cobertura') != 'completa':
        alertas.append({'afirmacion': 0, 'tipo': 'Auditoria_Cobertura_' + str(auditoria.get('cobertura')),
                        'detalle': auditoria.get('faltantes', '')})
    return alertas


def RepararConGroq(pregunta: str, afirmaciones: list[dict],
                   pasajes: dict[str, dict], cliente: Any, formato: dict,
                   alertas: list[dict], auditoria: dict) -> tuple[dict | None, dict]:
    """Un intento de corrección compacto; NO repite recuperación ni usa otro modelo.

    Solo recibe pasajes ya enviados, priorizando los pasajes citados. El llamador
    revalida íntegramente el JSON de salida. No se presume correcta la reparación.
    """
    if not getattr(cliente, 'soporta_json_estricto', False):
        return None, {}
    ids = list(dict.fromkeys(a.get('pasaje') for a in afirmaciones
                             if isinstance(a, dict) and a.get('pasaje') in pasajes))
    if not ids:
        return None, {}
    # Mantener las referencias originales. Agregar un pasaje adicional solo
    # cuando hay espacio, para que el modelo pueda eliminar atribuciones falsas.
    extras = [id_ for id_ in pasajes if id_ not in ids]
    ids += extras[:1]
    evidencias = [{'id': id_, 'fuente': pasajes[id_]['cita'],
                   'texto': _recorte_evidencia(str(pasajes[id_]['texto']), 1050)}
                  for id_ in ids[:3]]
    signos = [str(a.get('tipo', '')) for a in alertas][-5:]
    # No pasamos un texto de "respuesta correcta" (que no poseemos) ni la
    # referencia del banco. Solo la pregunta, el candidato y pasajes autenticados.
    consulta = {'pregunta': pregunta,
                'candidato': ' '.join(str(a.get('texto','')) for a in afirmaciones),
                'alertas': signos,
                'problemas_a_corregir': str(auditoria.get('faltantes', ''))[:240],
                'evidencia': evidencias}
    instrucciones = (
        'Reescribe una respuesta breve a la PREGUNTA original usando SOLO '
        'los pasajes con ID. No añadas reglas ni condiciones de otras entidades. '
        'Si ELIGIBLE IF indica X OR Y, ambas son alternativas y una sola '
        'no es requisito universal. Conserva cada/must/only/within y otras '
        'restricciones necesarias. Diferencia antecedente/sujeto de cada frase '
        'condicional: un requisito de un personaje no se transfiere a otro. '
        'Da primero la respuesta directa; elimina cualquier afirmación lateral. '
        '1-3 afirmaciones concisas, cada una con fuente y pasaje auténticos; '
        'si no hay base suficiente devuelve sin_evidencia. '
        'Si el esquema incluye funcion y sujeto, conserva esas etiquetas '
        '(respuesta, condicion o limite). Solo JSON del esquema.')
    # En la reparación el modelo solo puede elegir pasajes que realmente ve.
    # Su salida sigue siendo JSON Schema estricto y se revalida por el orquestador.
    formato_visible = copy.deepcopy(formato)
    propiedades = formato_visible['json_schema']['schema']['properties'][
        'afirmaciones']['items']['properties']
    propiedades['pasaje']['enum'] = [dato['id'] for dato in evidencias]
    propiedades['fuente']['enum'] = sorted({dato['fuente'] for dato in evidencias})
    resultado = cliente.generar([
        {'role': 'system', 'content': instrucciones},
        {'role': 'user', 'content': json.dumps(consulta, ensure_ascii=False,
                                            separators=(',', ':'))}
    ], max_tokens=460, formato_respuesta=formato_visible)
    if resultado.get('finalizacion') not in (None, 'stop'):
        return None, resultado.get('uso', {})
    try:
        datos = json.loads(resultado.get('texto', ''))
    except (TypeError, ValueError):
        return None, resultado.get('uso', {})
    return datos if isinstance(datos, dict) else None, resultado.get('uso', {})
