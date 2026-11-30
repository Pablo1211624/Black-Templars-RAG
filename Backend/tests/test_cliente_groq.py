"""Pruebas offline de Groq. Nunca se conecta a la API."""
import json
from urllib.error import HTTPError, URLError

import pytest
from app.Generacion.ClienteGroq import ClienteGroq, ErrorGroq, URL_GROQ, MODELO_GROQ_DEFECTO

MENSAJES = [{'role': 'system', 'content': 'Contesta con fuentes.'},
            {'role': 'user', 'content': '¿Qué es coherencia?'}]


def correcto(payload=None):
    return {'model': 'openai/gpt-oss-20b', 'choices': [{'message': {'content': 'Un texto. [F1]'},
            'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 40, 'completion_tokens': 20, 'total_tokens': 60}}


def test_clave_no_se_necesita_al_importar_ni_instanciar(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    assert ClienteGroq().modelo == MODELO_GROQ_DEFECTO


def test_no_clave_falla_antes_de_red(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    with pytest.raises(ErrorGroq, match='GROQ_API_KEY'):
        ClienteGroq().generar(MENSAJES)


def test_respuesta_fake_y_tokens():
    capturas = []
    cliente = ClienteGroq(transporte=lambda p: capturas.append(p) or correcto(p))
    resp = cliente.generar(MENSAJES)
    assert resp['texto'] == 'Un texto. [F1]'
    assert resp['uso']['total_tokens'] == 60
    assert capturas[0]['model'] == MODELO_GROQ_DEFECTO
    assert capturas[0]['stream'] is False
    assert capturas[0]['max_completion_tokens'] == 1400


def test_modelo_configurable(monkeypatch):
    monkeypatch.setenv('GROQ_MODEL', 'otro/modelo')
    assert ClienteGroq(transporte=correcto).modelo == 'otro/modelo'
    assert ClienteGroq(modelo='eleccion/explicita', transporte=correcto).modelo == 'eleccion/explicita'


@pytest.mark.parametrize('timeout', [0, -1, 121, 2.0, True])
def test_timeout_fuera_de_rango(timeout):
    with pytest.raises(ValueError):
        ClienteGroq(timeout=timeout, transporte=correcto)


@pytest.mark.parametrize('max_tokens', [0, 63, 4097, True, 90.1])
def test_max_tokens_invalido(max_tokens):
    with pytest.raises(ValueError):
        ClienteGroq(transporte=correcto).generar(MENSAJES, max_tokens=max_tokens)


@pytest.mark.parametrize('mensajes', [[], [{'role': 'system', 'content': 'a'}],
    [{'role': 'user', 'content': 'a'}, {'role': 'system', 'content': 'b'}],
    [{'role': 'system', 'content': ''}, {'role': 'user', 'content': 'b'}],
    'hola', [{'role': 'developer', 'content': 'a'}, {'role': 'user', 'content': 'b'}]])
def test_mensajes_incorrectos(mensajes):
    with pytest.raises(ValueError):
        ClienteGroq(transporte=correcto).generar(mensajes)


@pytest.mark.parametrize('respuesta', [None, [], {}, {'choices': []}, {'choices': [{}]},
    {'choices': [{'message': {'content': ''}}]}, {'choices': [{'message': {'content': None}}]}])
def test_formato_groq_incorrecto(respuesta):
    with pytest.raises(ErrorGroq):
        ClienteGroq(transporte=lambda _: respuesta).generar(MENSAJES)


def test_uso_tokens_descarta_campos_no_enteros():
    res = correcto()
    res['usage'] = {'prompt_tokens': -1, 'completion_tokens': 0, 'total_tokens': 'abc'}
    assert ClienteGroq(transporte=lambda _: res).generar(MENSAJES)['uso'] == {'completion_tokens': 0}


def test_clave_no_se_muestra_al_fallar_http(monkeypatch):
    def fallo(req, timeout):
        assert req.get_header('Authorization') == 'Bearer SUPER_SECRETO'
        assert req.full_url == URL_GROQ
        raise HTTPError(URL_GROQ, 429, 'token SUPER_SECRETO', {}, None)
    monkeypatch.setattr('app.Generacion.ClienteGroq.urlopen', fallo)
    with pytest.raises(ErrorGroq) as ex:
        ClienteGroq(api_key='SUPER_SECRETO').generar(MENSAJES)
    assert 'SUPER_SECRETO' not in str(ex.value)
    assert '429' in str(ex.value)


@pytest.mark.parametrize('estado', [401, 403, 500])
def test_estado_http_sin_cuerpo_ni_clave(monkeypatch, estado):
    def fallo(req, timeout):
        raise HTTPError(URL_GROQ, estado, 'SUPER_SECRETO', {}, None)
    monkeypatch.setattr('app.Generacion.ClienteGroq.urlopen', fallo)
    with pytest.raises(ErrorGroq) as exc:
        ClienteGroq(api_key='SUPER_SECRETO').generar(MENSAJES)
    assert 'SUPER_SECRETO' not in str(exc.value)


def test_error_de_red_sin_exponer_detalles(monkeypatch):
    monkeypatch.setattr('app.Generacion.ClienteGroq.urlopen',
                        lambda req, timeout: (_ for _ in ()).throw(URLError('clave-secreta')))
    with pytest.raises(ErrorGroq) as ex:
        ClienteGroq(api_key='SUPER_SECRETO').generar(MENSAJES)
    assert 'clave-secreta' not in str(ex.value)


def test_gpt_oss_usa_razonamiento_bajo_sin_exponerlo():
    llamadas = []
    ClienteGroq(transporte=lambda p: llamadas.append(p) or correcto()).generar(MENSAJES)
    assert llamadas[0]['reasoning_effort'] == 'low'
    assert llamadas[0]['include_reasoning'] is False


def test_modelo_distinto_no_recibe_opciones_incompatibles():
    llamadas = []
    ClienteGroq(modelo='otro/modelo', transporte=lambda p: llamadas.append(p) or correcto()).generar(MENSAJES)
    assert 'reasoning_effort' not in llamadas[0]
    assert 'include_reasoning' not in llamadas[0]
