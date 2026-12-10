"""Control conservador de tokens por pregunta; sin tokenizer ni dependencias.

No predice perfectamente el tokenizador de Groq. La estimación previa permite
reducir el riesgo de TPM; la cuota real se actualiza con `usage.total_tokens`.
El límite por pregunta no es un limitador global del proveedor: ejecutar otros
procesos simultáneamente también consume TPM/TPD.
"""
from __future__ import annotations

import json
from math import ceil
from typing import Any

from .ClienteGroq import ClienteGroq

LIMITE_PREGUNTA_DEFECTO = 4600
LIMITE_DIARIO_LOCAL_DEFECTO = 160000
MAX_SALIDA_GENERACION = 850
MAX_SALIDA_AUDITORIA = 440
RESERVA_SEGURIDAD = 180


class PresupuestoInsuficiente(RuntimeError):
    """No se enviará la petición por riesgo de superar el presupuesto."""


def EstimarTokensPeticion(mensajes: list[dict], max_tokens: int,
                          formato_respuesta: dict | None = None, *,
                          bytes_por_token: float = 2.0) -> int:
    """Estimación deliberadamente conservadora, NO conteo exacto de Groq.

    Considera UTF-8, esquema JSON, encabezados y capacidad máxima de salida.
    `bytes/2` no es una cota matemática para todos los tokenizadores; el
    margen complementario y la cuota 4.6k dan espacio frente a 8k TPM.
    """
    payload = {'messages': mensajes}
    if formato_respuesta is not None:
        payload['response_format'] = formato_respuesta
    tam = len(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    if not 2.0 <= bytes_por_token <= 2.6:
        raise ValueError('Estimación fuera de los límites de seguridad')
    return ceil(tam / bytes_por_token) + 110 + max_tokens


class ClienteGroqPresupuestado(ClienteGroq):
    """Envoltorio compatible con `isinstance(ClienteGroq)` del proyecto.

    Cuenta planificación, generación y auditoría bajo la misma cuota. Siempre
    respeta el max_tokens solicitado si es inferior al máximo de generación.
    """

    def __init__(self, cliente: ClienteGroq, *, limite: int = LIMITE_PREGUNTA_DEFECTO):
        if not isinstance(cliente, ClienteGroq):
            raise TypeError('Se necesita un ClienteGroq')
        if type(limite) is not int or not 1500 <= limite <= 6000:
            raise ValueError('Presupuesto por pregunta fuera de rango (1500-6000)')
        self._original = cliente
        self.modelo = cliente.modelo
        self.limite = limite
        self.consumidos = 0
        self.estimaciones = []
        self.usos = []
        # Calibración conservadora SOLO cuando Groq informa prompt_tokens.
        # Nunca suponemos que bytes/token coincide exactamente con el tokenizer.
        self._bytes_por_token = 2.0
        self.calibraciones = []

    def cabe(self, mensajes: list[dict], *, max_tokens: int,
             formato_respuesta: dict | None = None) -> bool:
        coste = EstimarTokensPeticion(mensajes, max_tokens, formato_respuesta,
                                      bytes_por_token=self._bytes_por_token)
        return self.consumidos + coste + RESERVA_SEGURIDAD <= self.limite

    def generar(self, mensajes: list[dict], *, max_tokens: int = MAX_SALIDA_GENERACION,
                formato_respuesta: dict | None = None) -> dict:
        if type(max_tokens) is not int or not 64 <= max_tokens <= MAX_SALIDA_GENERACION:
            raise ValueError('Salida fuera del máximo configurado para la consulta')
        estimado = EstimarTokensPeticion(mensajes, max_tokens, formato_respuesta,
                                         bytes_por_token=self._bytes_por_token)
        if not self.cabe(mensajes, max_tokens=max_tokens, formato_respuesta=formato_respuesta):
            raise PresupuestoInsuficiente(
                f'Petición omitida: estimación {estimado}, consumidos {self.consumidos}, '
                f'límite {self.limite}')
        respuesta = self._original.generar(mensajes, max_tokens=max_tokens,
                                          formato_respuesta=formato_respuesta)
        real = (respuesta.get('uso') or {}).get('total_tokens')
        if type(real) is not int or real < 0:
            real = estimado
        self.consumidos += real
        self.estimaciones.append(estimado)
        self.usos.append(real)
        uso = respuesta.get('uso') or {}
        prompt = uso.get('prompt_tokens')
        if type(prompt) is int and prompt > 0:
            payload = {'messages': mensajes}
            if formato_respuesta is not None:
                payload['response_format'] = formato_respuesta
            tam = len(json.dumps(payload, ensure_ascii=False,
                                 separators=(',', ':')).encode('utf-8'))
            relacion = tam / prompt
            # Conservar al menos 25% de holgura respecto de lo observado y
            # limitar la reducción del estimado al 23% (2.0 -> 2.6 bytes/token).
            candidata = min(2.6, max(2.0, relacion * 0.75))
            self._bytes_por_token = candidata
            self.calibraciones.append({'bytes_por_token_observados': round(relacion, 3),
                                      'factor_conservador': round(candidata, 3)})
        return respuesta

    def informe(self) -> dict:
        return {'limite_por_pregunta': self.limite,
                'tokens_registrados': self.consumidos,
                'llamadas_realizadas': len(self.usos),
                'estimaciones_pre_llamada': list(self.estimaciones),
                'uso_reportado_o_reservado': list(self.usos),
                'estimacion_no_exacta': True,
                'factor_calibrado_bytes_por_token': round(self._bytes_por_token, 3),
                'calibraciones': list(self.calibraciones)}
