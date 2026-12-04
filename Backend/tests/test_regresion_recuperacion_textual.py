"""Pruebas de causas generales tras el piloto de 10 consultas; sin Groq ni Chroma."""

from app.Recuperacion.ConsultasMultilingue import AmpliarConsultaLexica
from app.Generacion.AsistenteRAG import CrearMensajesPorPasajes
from app.Procesamiento.EvaluadorRecuperacionRAG import BuscadorLexico


def test_consulta_objetivos_distinge_target_y_objective():
    q = AmpliarConsultaLexica('¿Puedo seleccionar unidades enemigas como objetivos?')
    assert 'target' in q.lower().split()
    assert 'objective' not in q.lower().split()
    assert 'select' in q.lower().split()
    assert 'enemy' in q.lower().split()


def test_objetivos_de_mision_son_objectives_y_no_targets():
    q = AmpliarConsultaLexica('¿Cómo controlar los marcadores de objetivos?')
    assert 'objective' in q.lower().split()
    assert 'target' not in q.lower().split()


def test_consulta_arma_de_combate_traduce_un_termino_compuesto():
    q = AmpliarConsultaLexica('Si un arma de combate tiene A=2, ¿cuál es el máximo de objetivos?')
    for termino in ('weapon', 'melee', 'characteristic', 'target'):
        assert termino in q.lower().split()
    assert 'A=2' in q


def test_ingles_permanece_igual_sin_traduccion():
    q = 'While fighting, how many targets can a melee weapon select?'
    assert AmpliarConsultaLexica(q) == q


def test_bm25_en_regla_de_objetivos_no_se_distrae_por_objective_marker():
    def c(ident, contenido):
        return {'id': ident, 'texto_embedding': contenido,
                'texto_original_limpio': contenido,
                'metadata': {'documento':'core.pdf', 'pagina':16, 'seleccion_predeterminada': True}}
    vista = {'Esquema':'wh40k.vista.recuperacion.v1', 'Chunks':[
        c('regla', 'WHILE FIGHTING Select one or more enemy units to be the targets of that weapon. You cannot select more targets than that weapon A characteristic.'),
        c('marcador', 'A maximum of two units can control the objective marker with the enemy.'),
        c('marcador2', 'Objectives and enemy objectives are scored by unit control.'),
    ]}
    lexico = BuscadorLexico(vista)
    consulta = AmpliarConsultaLexica('Si un arma de combate tiene A=2, ¿cuál es el máximo de unidades enemigas que puede escoger como objetivos?')
    assert lexico.buscar(consulta, k=3)[0] == 'regla'


def test_prompt_no_convierta_excepcion_de_faq_en_regla_general():
    fuentes = [{'cita':'F1', 'documento':'core.pdf', 'pagina':40, 'seccion':'OVERRUN FIGHT 12.06',
                'ambito':'reglas_generales', 'version_candidata':'', 'vigencia_verificada':False, 'riesgos':[]}]
    pasajes = {'F1-P1': {'cita':'F1','texto':'OVERRUN FIGHT: ELIGIBLE IF your unit is unengaged.'}}
    mensajes = CrearMensajesPorPasajes('¿Puede una unidad no trabada realizar un Overrun Fight?', fuentes, pasajes)
    instrucciones = mensajes[0]['content']
    assert 'ELIGIBLE IF' in instrucciones
    assert 'FAQ' in instrucciones
    assert 'no anula la regla general' in instrucciones
