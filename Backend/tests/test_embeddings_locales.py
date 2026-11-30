"""Las pruebas NO descargan modelos."""
import math
import pytest

from app.Recuperacion.EmbeddingsLocales import EmbeddingsLocales, ValidarVectores


class ModeloFalso:
    def __init__(self):
        self.entradas = []
    def encode(self, textos):
        self.entradas.extend(textos)
        return [[len(t), 1.0] for t in textos]


def test_normaliza_vectores():
    vectores = ValidarVectores([[3, 4], [5, 12]], 2)
    assert vectores[0] == [0.6, 0.8]
    assert math.isclose(sum(x*x for x in vectores[1]), 1.0)


@pytest.mark.parametrize('v', [[[1, 2], [3]], [[float('nan'), 1]], [[float('inf'), 3]], [[0, 0]], [[]]])
def test_rechaza_vectores_incorrectos(v):
    with pytest.raises(ValueError):
        ValidarVectores(v, len(v))


def test_rechaza_cantidad_distinta():
    with pytest.raises(ValueError):
        ValidarVectores([[1, 2]], 2)


def test_codifica_por_lotes_sin_modelo_real(tmp_path):
    modelo = ModeloFalso()
    e = EmbeddingsLocales(tmp_path, modelo=modelo)
    r = e.codificar(['reglas', 'Black Templars', 'movimiento'], lote=2)
    assert len(r) == 3 and e.dimension == 2
    assert modelo.entradas == ['reglas', 'Black Templars', 'movimiento']


@pytest.mark.parametrize('entrada', [[''], ['a', '  '], [None]])
def test_rechaza_textos_inutiles(tmp_path, entrada):
    with pytest.raises(ValueError):
        EmbeddingsLocales(tmp_path, modelo=ModeloFalso()).codificar(entrada)


def test_lista_vacia_retorna_vacia(tmp_path):
    assert EmbeddingsLocales(tmp_path, modelo=ModeloFalso()).codificar([]) == []


def test_dimension_se_mantiene(tmp_path):
    e = EmbeddingsLocales(tmp_path, modelo=ModeloFalso())
    e.codificar(['uno'])
    assert e.dimension == 2
    assert len(e.codificar(['dos'])[0]) == 2


def test_no_acepta_ruta_fuera_de_proyecto(tmp_path):
    from app.Recuperacion.EmbeddingsLocales import _dentro
    with pytest.raises(ValueError):
        _dentro(tmp_path, tmp_path.parent)
