"""Regresión offline del encabezado HTTP de Groq. No utiliza API ni claves reales."""
import io
import json

from app.Generacion.ClienteGroq import ClienteGroq, USER_AGENT_GROQ, URL_GROQ

MENSAJES = [
    {"role": "system", "content": "Responde con citas."},
    {"role": "user", "content": "¿Qué hace la habilidad?"},
]


def test_cliente_identifica_su_aplicacion_y_no_usa_user_agent_urllib(monkeypatch):
    observados = []

    def simular_urlopen(req, timeout):
        observados.append(req)
        respuesta = io.BytesIO(json.dumps({
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"content": "Evidencia. [F1]"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10},
        }).encode("utf-8"))
        respuesta.status = 200
        respuesta.headers = {}
        return respuesta

    monkeypatch.setattr("app.Generacion.ClienteGroq.urlopen", simular_urlopen)
    resultado = ClienteGroq(api_key="PRUEBA_NO_REAL").generar(MENSAJES)
    assert resultado["texto"] == "Evidencia. [F1]"
    assert len(observados) == 1
    solicitud = observados[0]
    assert solicitud.full_url == URL_GROQ
    assert solicitud.get_header("User-agent") == USER_AGENT_GROQ
    assert not solicitud.get_header("User-agent").lower().startswith("python-urllib")
    assert solicitud.get_header("Authorization") == "Bearer PRUEBA_NO_REAL"


def test_el_user_agent_no_contiene_la_clave():
    assert "gsk_" not in USER_AGENT_GROQ
    assert " " not in USER_AGENT_GROQ
