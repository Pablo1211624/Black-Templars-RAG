"""Cliente mínimo de Groq Chat Completions usando únicamente la biblioteca estándar.

No envía PDFs ni bases completas: recibe mensajes con evidencia recuperada.
No realiza peticiones en el constructor. La clave solo se lee de GROQ_API_KEY.
Se puede inyectar `transporte(payload)` en pruebas, sin tocar la red.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

URL_GROQ = 'https://api.groq.com/openai/v1/chat/completions'
USER_AGENT_GROQ = 'ProyectoRAGWH40K/1.0'
MODELO_GROQ_DEFECTO = 'openai/gpt-oss-20b'
MODELOS_JSON_ESTRICTO = frozenset(('openai/gpt-oss-20b', 'openai/gpt-oss-120b'))


class ErrorGroq(RuntimeError):
    """Error con mensaje seguro, sin exponer credenciales ni el contenido enviado."""


def _diagnosticar_429(ex: HTTPError) -> str:
    """Diagnóstico seguro: la razón solo se afirma si Groq la comunica.

    Los encabezados x-ratelimit-limit-tokens y remaining-tokens corresponden
    a TPM (minuto), no a TPD (día). `retry-after` indica segundos de espera.
    """
    import re
    try:
        bruto = ex.read(2048)
        obj = json.loads(bruto.decode('utf-8', errors='replace'))
        mensaje = obj.get('error', {}).get('message', '')
        if not isinstance(mensaje, str):
            mensaje = ''
    except (ValueError, TypeError, AttributeError, OSError):
        mensaje = ''
    m = mensaje.casefold()
    if re.search(r'tokens?\s+per\s+day|tokens?\s*/\s*day|\btpd\b', m):
        causa = 'cuota de tokens por día alcanzada.'
    elif re.search(r'tokens?\s+per\s+minute|tokens?\s*/\s*minute|\btpm\b', m):
        causa = 'límite de tokens por minuto alcanzado.'
    elif re.search(r'requests?\s+per\s+day|requests?\s*/\s*day|\brpd\b', m):
        causa = 'límite de solicitudes por día alcanzado.'
    elif re.search(r'requests?\s+per\s+minute|requests?\s*/\s*minute|\brpm\b', m):
        causa = 'límite de solicitudes por minuto alcanzado.'
    else:
        causa = 'límite del proveedor alcanzado; no se puede determinar si es diario o por minuto.'
    espera = ex.headers.get('Retry-After', '') if ex.headers is not None else ''
    if re.fullmatch(r'\d{1,7}(?:\.\d{1,3})?', str(espera).strip()):
        causa += f' Retry-After: {espera} segundos.'
    return causa


class ClienteGroq:
    def __init__(self, *, modelo: str | None = None, api_key: str | None = None,
                 timeout: int = 40, transporte: Callable[[dict], dict] | None = None):
        self.modelo = modelo or os.environ.get('GROQ_MODEL') or MODELO_GROQ_DEFECTO
        if not isinstance(self.modelo, str) or not self.modelo.strip():
            raise ValueError('Identificador de modelo inválido')
        if type(timeout) is not int or not 1 <= timeout <= 120:
            raise ValueError('Timeout fuera de rango')
        self.api_key = api_key if api_key is not None else os.environ.get('GROQ_API_KEY', '')
        self.timeout = timeout
        self.transporte = transporte

    def _enviar(self, payload: dict) -> dict:
        if self.transporte is not None:
            return self.transporte(payload)
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ErrorGroq('Falta GROQ_API_KEY. Configúrala en el entorno; no la escribas en código ni en Git.')
        req = Request(URL_GROQ,
                      data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization': f'Bearer {self.api_key.strip()}',
                               'User-Agent': USER_AGENT_GROQ,
                               'Content-Type': 'application/json',
                               'Accept': 'application/json'},
                      method='POST')
        try:
            with urlopen(req, timeout=self.timeout) as response:
                if response.status != 200:
                    raise ErrorGroq(f'Groq devolvió HTTP {response.status}')
                if int(response.headers.get('Content-Length', '0') or 0) > 2_000_000:
                    raise ErrorGroq('Respuesta de Groq demasiado grande')
                bruto = response.read(2_000_001)
                if len(bruto) > 2_000_000:
                    raise ErrorGroq('Respuesta de Groq demasiado grande')
                return json.loads(bruto.decode('utf-8'))
        except HTTPError as ex:
            if ex.code == 429:
                # 429 puede significar tokens/solicitudes por MINUTO o por DÍA.
                # No asumir reinicio diario: usar únicamente lo comunicado
                # por Groq, sin exponer la solicitud, la clave ni el error bruto.
                detalle = _diagnosticar_429(ex)
                raise ErrorGroq('Groq devolvió HTTP 429: ' + detalle +
                                ' No hay reintentos automáticos.') from None
            if ex.code in (401, 403):
                raise ErrorGroq(f'Groq devolvió HTTP {ex.code}: verifica tu clave y permisos.') from None
            raise ErrorGroq(f'Groq devolvió HTTP {ex.code}.') from None
        except (URLError, TimeoutError) as ex:
            raise ErrorGroq('No se pudo contactar con Groq (red o tiempo de espera).') from None
        except (UnicodeError, json.JSONDecodeError) as ex:
            raise ErrorGroq('Groq devolvió contenido no JSON válido.') from None

    @property
    def soporta_json_estricto(self) -> bool:
        """Solo los modelos verificados en la documentación de Groq."""
        return self.modelo in MODELOS_JSON_ESTRICTO

    def generar(self, mensajes: list[dict], *, max_tokens: int = 1400,
                formato_respuesta: dict | None = None) -> dict:
        if (not isinstance(mensajes, list) or len(mensajes) != 2 or
                any(not isinstance(m, dict) or m.get('role') not in ('system', 'user')
                    or not isinstance(m.get('content'), str) or not m['content'].strip() for m in mensajes) or
                [m['role'] for m in mensajes] != ['system', 'user']):
            raise ValueError('Se necesitan mensajes system y user válidos')
        if type(max_tokens) is not int or not 64 <= max_tokens <= 4096:
            raise ValueError('max_tokens debe estar entre 64 y 4096')
        solicitud = {
            'model': self.modelo, 'messages': mensajes,
            'max_completion_tokens': max_tokens, 'stream': False,
        }
        if formato_respuesta is not None:
            if (not self.soporta_json_estricto or not isinstance(formato_respuesta, dict)
                    or formato_respuesta.get('type') != 'json_schema'
                    or not isinstance(formato_respuesta.get('json_schema'), dict)
                    or formato_respuesta['json_schema'].get('strict') is not True):
                raise ValueError('Formato JSON estricto no soportado o inválido para este modelo')
            solicitud['response_format'] = formato_respuesta
        if self.modelo.startswith('openai/gpt-oss-'):
            solicitud['reasoning_effort'] = 'low'
            solicitud['include_reasoning'] = False
        datos = self._enviar(solicitud)
        if not isinstance(datos, dict):
            raise ErrorGroq('Groq devolvió una respuesta inesperada.')
        try:
            alternativa = datos['choices'][0]
            texto = alternativa['message']['content']
            modelo_respuesta = datos.get('model') or self.modelo
            uso = datos.get('usage') or {}
            if not isinstance(texto, str) or not texto.strip() or not isinstance(uso, dict):
                raise ValueError('Contenido vacío o campos inválidos')
        except (TypeError, KeyError, IndexError, ValueError):
            raise ErrorGroq('Groq no devolvió una respuesta textual utilizable.') from None
        uso_limpio = {k: uso[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                      if type(uso.get(k)) is int and uso[k] >= 0}
        # Groq informa los aciertos de caché en usage.prompt_tokens_details.
        # Antes se perdían al filtrar usage y el evaluador contaba toda la
        # entrada como sujeta a los límites, incluso la caché real.
        detalle = uso.get('prompt_tokens_details')
        if isinstance(detalle, dict):
            cache = detalle.get('cached_tokens')
            if type(cache) is int and cache >= 0:
                entrada = uso_limpio.get('prompt_tokens')
                total = uso_limpio.get('total_tokens')
                if (entrada is None or cache <= entrada) and (total is None or cache <= total):
                    uso_limpio['prompt_tokens_details'] = {'cached_tokens': cache}
        return {'texto': texto.strip(), 'modelo': str(modelo_respuesta),
                'uso': uso_limpio,
                'finalizacion': alternativa.get('finish_reason')}
