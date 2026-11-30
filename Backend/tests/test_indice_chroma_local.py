import copy
import pytest

from app.Recuperacion.IndiceChromaLocal import (
    ValidarVista, HuellaVista, _metadata, _ruta_protegida,
    IndexarVista, BuscarEvidencias,
)


def vista():
    return {'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': [
        {'id': 'a', 'texto_embedding': 'Sword Brethren Black Templars',
         'texto_original_limpio': 'Espada: +1 OC',
         'metadata': {'documento': 'BlackTemplars.pdf', 'pagina': 2,
                      'tipo_documento': 'faccion', 'ambito': 'reglas_de_faccion',
                      'seleccion_predeterminada': True}},
        {'id': 'b', 'texto_embedding': 'Marzo 2025 puntos',
         'texto_original_limpio': 'Dos modelos: 120 pts',
         'metadata': {'documento': 'Munitorum.pdf', 'pagina': 7,
                      'tipo_documento': 'puntos', 'ambito': 'historico',
                      'seleccion_predeterminada': False}},
    ]}


class FakeEmbeddings:
    nombre = 'modelo-de-prueba'
    def codificar(self, textos, *, lote=32):
        return [[0.6, 0.8] for t in textos]


class FakeCollection:
    def __init__(self, nombre, metadata):
        self.name = nombre
        self.metadata = metadata
        self.filas = {}
        self.consultas = []

    def modify(self, metadata):
        self.metadata = metadata

    def count(self):
        return len(self.filas)

    def upsert(self, *, ids, embeddings, documents, metadatas):
        for i, ident in enumerate(ids):
            self.filas[ident] = {'vector': embeddings[i], 'texto': documents[i], 'metadata': metadatas[i]}

    def query(self, *, query_embeddings, n_results, include, where=None):
        self.consultas.append({'vector': query_embeddings, 'where': where, 'k': n_results})
        filas = [(k, v) for k, v in self.filas.items()
                 if not where or v['metadata'].get('seleccion_predeterminada') is True]
        filas = filas[:n_results]
        return {'ids': [[x[0] for x in filas]], 'metadatas': [[x[1]['metadata'] for x in filas]],
                'documents': [[x[1]['texto'] for x in filas]],
                'distances': [[float(i) for i in range(len(filas))]]}


class FakeClient:
    def __init__(self):
        self.colecciones = {}

    def list_collections(self):
        return list(self.colecciones.values())

    def get_collection(self, *, name):
        return self.colecciones[name]

    def create_collection(self, *, name, metadata):
        coleccion = FakeCollection(name, metadata)
        self.colecciones[name] = coleccion
        return coleccion

    def delete_collection(self, *, name):
        del self.colecciones[name]


def test_valida_vista_bien():
    ValidarVista(vista())


@pytest.mark.parametrize('campo,valor', [('id', 'a'), ('texto_embedding', ''), ('metadata', None)])
def test_vista_rota_rechazada(campo, valor):
    v = vista()
    v['Chunks'][1][campo] = valor
    with pytest.raises(ValueError):
        ValidarVista(v)


def test_ambito_debe_ser_booleano():
    v = vista()
    v['Chunks'][0]['metadata']['seleccion_predeterminada'] = 'True'
    with pytest.raises(ValueError):
        ValidarVista(v)


def test_huella_estable_y_cambia_si_texto_cambia():
    original = vista()
    assert HuellaVista(original) == HuellaVista(copy.deepcopy(original))
    original['Chunks'][0]['texto_embedding'] += ' nuevo'
    assert HuellaVista(original) != HuellaVista(vista())


def test_metadatos_solo_escalares():
    assert all(isinstance(v, (str, int, float, bool)) for v in _metadata(vista()['Chunks'][0]).values())


def test_ruta_indice_protegida(tmp_path):
    with pytest.raises(ValueError):
        _ruta_protegida(tmp_path, tmp_path.parent)


def test_indexa_y_no_muta_documentos(tmp_path):
    v = vista()
    copia = copy.deepcopy(v)
    cliente = FakeClient()
    r = IndexarVista(v, proyecto=tmp_path, embeddings=FakeEmbeddings(), cliente=cliente, lote=1)
    assert r['Total'] == 2 and r['Existentes'] == 2
    assert v == copia
    assert cliente.get_collection(name=r['Coleccion']).metadata['estado'] == 'listo'
    c = cliente.get_collection(name=r['Coleccion'])
    assert c.filas['a']['texto'] == 'Espada: +1 OC'


def test_idempotente_segunda_indexacion(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    r = IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    assert r['Reutilizado'] is True and r['Insertados'] == 0


def test_cambio_corpus_obliga_reconstruir(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    distinto = vista()
    distinto['Chunks'][1]['texto_embedding'] = 'otro contenido'
    with pytest.raises(ValueError, match='otro corpus'):
        IndexarVista(distinto, proyecto=tmp_path, embeddings=e, cliente=cliente)
    r = IndexarVista(distinto, proyecto=tmp_path, embeddings=e, cliente=cliente, reconstruir=True)
    assert r['Existentes'] == 2


def test_cambio_modelo_obliga_reconstruir(tmp_path):
    cliente = FakeClient()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=FakeEmbeddings(), cliente=cliente)
    class Otro(FakeEmbeddings):
        nombre = 'otro-modelo'
    with pytest.raises(ValueError):
        IndexarVista(vista(), proyecto=tmp_path, embeddings=Otro(), cliente=cliente)


def test_consulta_predeterminada_filtra_fuentes_especiales(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    c = cliente.get_collection(name='wh40k_rag_documentos_v1')
    r = BuscarEvidencias('qué hace la espada', embeddings=e, coleccion=c)
    assert [x['id'] for x in r] == ['a']
    assert c.consultas[-1]['where'] == {'seleccion_predeterminada': True}


def test_consulta_explicita_puede_ver_historicos(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    c = cliente.get_collection(name='wh40k_rag_documentos_v1')
    r = BuscarEvidencias('puntos 2025', embeddings=e, coleccion=c, ambito='explicito')
    assert [x['id'] for x in r] == ['a', 'b']
    assert c.consultas[-1]['where'] is None


def test_no_consulta_con_otro_modelo(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    c = cliente.get_collection(name='wh40k_rag_documentos_v1')
    class Otro(FakeEmbeddings):
        nombre = 'otro'
    with pytest.raises(ValueError):
        BuscarEvidencias('pregunta', embeddings=Otro(), coleccion=c)


def test_no_consulta_con_indice_incompleto(tmp_path):
    cliente = FakeClient()
    e = FakeEmbeddings()
    IndexarVista(vista(), proyecto=tmp_path, embeddings=e, cliente=cliente)
    c = cliente.get_collection(name='wh40k_rag_documentos_v1')
    c.metadata['estado'] = 'en_proceso'
    with pytest.raises(ValueError):
        BuscarEvidencias('pregunta', embeddings=e, coleccion=c)


def test_no_indexa_si_presupuesto_es_insuficiente(tmp_path):
    with pytest.raises(RuntimeError):
        IndexarVista(vista(), proyecto=tmp_path, embeddings=FakeEmbeddings(), cliente=FakeClient(), limite_bytes=10)


def test_lote_invalido(tmp_path):
    with pytest.raises(ValueError):
        IndexarVista(vista(), proyecto=tmp_path, embeddings=FakeEmbeddings(), cliente=FakeClient(), lote=0)


def test_no_se_permite_vista_vacia():
    with pytest.raises(ValueError):
        ValidarVista({'Esquema': 'wh40k.vista.recuperacion.v1', 'Chunks': []})
