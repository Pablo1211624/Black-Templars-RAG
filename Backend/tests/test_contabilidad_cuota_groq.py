"""Regresiones offline: día UTC frente a 24h, cache real, CSV y límites.

Ninguna prueba realiza solicitudes a Groq ni carga modelos.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

from app.Generacion.ClienteGroq import ClienteGroq
from evaluacion import EvaluarCalidadRAG as ev


NOW = datetime(2026, 12, 4, 22, 55, tzinfo=timezone.utc)


def escribir_csv(carpeta: Path, nombre: str, filas: list[dict]) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / nombre
    campos = ['fecha_utc', 'id', 'modelo', 'tokens_totales', 'tokens_cache',
              'respuesta_rag']
    with ruta.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    return ruta


def fila(fecha: str, ident: str, total: int, cache=0, modelo='openai/gpt-oss-20b'):
    return {'fecha_utc': fecha, 'id': ident, 'modelo': modelo,
            'tokens_totales': str(total), 'tokens_cache': str(cache),
            'respuesta_rag': f'respuesta {ident}'}


def test_dia_utc_y_24h_no_son_lo_mismo(tmp_path):
    escribir_csv(tmp_path, 'evaluacion_demo_v1_k5.csv', [
        fila('2026-12-03T23:51:00+00:00', 'antes', 120_000),
        fila('2026-12-04T22:35:00+00:00', 'hoy', 70_000, 3000),
    ])
    s = ev.estadisticas_consumo(tmp_path, ahora=NOW, modelo='openai/gpt-oss-20b')
    assert s['ultimas_24h']['bruto'] == 190_000
    assert s['dia_utc']['bruto'] == 70_000
    assert s['dia_utc']['cache'] == 3000
    assert s['dia_utc']['cuota'] == 67_000
    assert ev.tokens_ultimas_24h(tmp_path, ahora=NOW) == 190_000
    assert ev.tokens_del_dia_utc(tmp_path, ahora=NOW, modelo='openai/gpt-oss-20b') == 67_000
    # Guatemala sigue en el 4 de diciembre para esta hora, no para la anterior.
    assert s['dia_guatemala']['bruto'] == 70_000


def test_dia_guatemala_difiere_del_utc_cerca_de_medianoche(tmp_path):
    escribir_csv(tmp_path, 'evaluacion_ej_v1_k5.csv', [
        fila('2026-12-04T00:20:00+00:00', 'x', 1500),
    ])
    referencia = datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc)
    s = ev.estadisticas_consumo(tmp_path, ahora=referencia)
    assert s['dia_utc']['bruto'] == 1500
    assert s['dia_guatemala']['bruto'] == 1500
    assert s['fecha_guatemala'] == '2026-12-03'
    # Un evento del día UTC previo puede aparecer en la misma fecha Guatemala.
    escribir_csv(tmp_path, 'evaluacion_ej_v2_k5.csv', [
        fila('2026-12-03T23:30:00+00:00', 'y', 2200),
    ])
    s = ev.estadisticas_consumo(tmp_path, ahora=referencia)
    assert s['dia_utc']['bruto'] == 1500
    assert s['dia_guatemala']['bruto'] == 3700


def test_csv_historico_sin_cache_no_inventa_descuentos(tmp_path):
    escribir_csv(tmp_path, 'evaluacion_old_v1_k5.csv', [
        fila('2026-12-04T10:00:00+00:00', 'old', 5000, ''),
    ])
    s = ev.estadisticas_consumo(tmp_path, ahora=NOW)
    assert s['dia_utc']['cuota'] == 5000
    assert s['dia_utc']['cache'] == 0


def test_copias_del_csv_no_duplican_consumo_y_reintento_real_si(tmp_path):
    original = [fila('2026-12-04T12:00:00+00:00', 'q1', 1000)]
    escribir_csv(tmp_path, 'evaluacion_ab_v1_k5.csv', original)
    escribir_csv(tmp_path / 'historico', 'evaluacion_copia_v1_k5.csv', original)
    escribir_csv(tmp_path, 'evaluacion_nueva_v2_k5.csv', [
        fila('2026-12-04T12:01:00+00:00', 'q1', 1200),
    ])
    s = ev.estadisticas_consumo(tmp_path, ahora=NOW)
    assert s['dia_utc']['bruto'] == 2200
    assert s['duplicados_omitidos'] == 1


def test_descuenta_cache_solo_cuando_se_informa_y_acota_a_total(tmp_path):
    escribir_csv(tmp_path, 'evaluacion_test_v1_k5.csv', [
        fila('2026-12-04T12:00:00+00:00', 'q1', 1000, 120),
        fila('2026-12-04T12:01:00+00:00', 'q2', 1000, 5000),
    ])
    s = ev.estadisticas_consumo(tmp_path, ahora=NOW)
    assert s['dia_utc']['cache'] == 1120
    assert s['dia_utc']['cuota'] == 880


def test_modelos_diferentes_no_mezclados_cuando_se_filtra(tmp_path):
    escribir_csv(tmp_path, 'evaluacion_mix_v1_k5.csv', [
        fila('2026-12-04T12:00:00+00:00', 'q1', 1000),
        fila('2026-12-04T12:01:00+00:00', 'q2', 5000, 0, 'otro/modelo'),
    ])
    assert ev.estadisticas_consumo(tmp_path, ahora=NOW, modelo='openai/gpt-oss-20b')['dia_utc']['bruto'] == 1000
    assert ev.estadisticas_consumo(tmp_path, ahora=NOW)['dia_utc']['bruto'] == 6000


def test_cliente_groq_no_descarta_prompt_tokens_details():
    def simular(_):
        return {'choices':[{'message':{'content':'Respuesta [F1]'}}],
                'usage': {'prompt_tokens':1000,'completion_tokens':100,'total_tokens':1100,
                          'prompt_tokens_details': {'cached_tokens':200}}}
    r = ClienteGroq(api_key='simulada', transporte=simular).generar([
        {'role':'system','content':'Evidencia'},
        {'role':'user','content':'Pregunta'}])
    assert r['uso']['prompt_tokens_details']['cached_tokens'] == 200
    assert r['uso']['total_tokens'] == 1100


def test_uso_de_cache_invalida_no_es_aceptado():
    def simular(_):
        return {'choices':[{'message':{'content':'Respuesta [F1]'}}],
                'usage': {'prompt_tokens':10,'completion_tokens':10,'total_tokens':20,
                          'prompt_tokens_details': {'cached_tokens':2000}}}
    r = ClienteGroq(api_key='simulada', transporte=simular).generar([
        {'role':'system','content':'Evidencia'},
        {'role':'user','content':'Pregunta'}])
    assert 'prompt_tokens_details' not in r['uso']


def test_suma_uso_con_cache_del_asistente_y_presupuesto():
    r = {'UsoTokens':{'total_tokens':500,'prompt_tokens':400,
                      'prompt_tokens_details':{'cached_tokens':200}},
         'UsoTokensAuditoria':{'total_tokens':300,'prompt_tokens':250,
                              'prompt_tokens_details':{'cached_tokens':100}},
         'UsoTokensPlanificador':{},
         'PresupuestoTokens':{'tokens_registrados':800}}
    assert ev._uso_total_y_cache(r) == (800,300)
    r['PresupuestoTokens']['tokens_registrados']=900
    assert ev._uso_total_y_cache(r) == (900,300)


def test_estado_cuota_no_necesita_banco_ni_carga_modelos(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['evaluacion.EvaluarCalidadRAG', '--estado-cuota'])
    ev.main()
    t = capsys.readouterr().out
    assert 'Día UTC' in t
    assert 'Cross-Encoder' not in t


def test_evaluador_ignora_el_tope_diario_local_y_sigue_con_por_consulta(tmp_path, monkeypatch, capsys):
    """Antes se detenía al superar 160k según CSV; ahora siempre continúa."""
    import types
    monkeypatch.chdir(tmp_path)
    (tmp_path/'evaluacion').mkdir()
    (tmp_path/'evaluacion/BancoPreguntasRAG.json').write_text(
        json.dumps({'Casos':[{'id':'caso_1'}]}), encoding='utf-8')
    escribir_csv(tmp_path/'preprocesos', 'evaluacion_legacy_v1_k5.csv', [
        fila(datetime.now(timezone.utc).isoformat(), 'previo', 200_000),
    ])
    monkeypatch.setenv('GROQ_API_KEY', 'falsa')
    monkeypatch.setattr(ev, 'huella_implementacion', lambda *args, **kw: 'prueba')
    caso = {'id':'caso_1', 'pregunta_es':'Pregunta', 'ambito_consulta':'',
            'respuesta_referencia':'Respuesta',
            '_evidencias_resueltas':[{'ids_aceptados':['s1']}]}
    monkeypatch.setattr(ev, 'cargar_casos', lambda *args: ({}, [caso]))
    monkeypatch.setattr(ev, 'estadisticas_consumo', lambda *args, **kw:
                        (_ for _ in ()).throw(AssertionError('No debe contar el día')))
    modulo = types.ModuleType('app.Generacion.AsistenteRAG')
    modulo.CrearBuscadorReal = lambda **kw: object()
    def responder(*args, **kwargs):
        assert kwargs['limite_tokens_consulta'] == 4600
        return {'Estado':'RespuestaConCitas','Respuesta':'Respuesta [F1]',
                'Fuentes':[{'id':'s1','cita':'F1','documento':'rules.pdf','pagina':1}],
                'CitasUsadas':['F1'], 'UsoTokens':{'total_tokens':800}}
    modulo.ResponderPregunta = responder
    monkeypatch.setitem(sys.modules, modulo.__name__, modulo)
    monkeypatch.setattr(sys, 'argv', ['evaluacion.EvaluarCalidadRAG',
                                     '--presupuesto-dia','10000'])
    ev.main()
    salida = capsys.readouterr().out
    assert 'Sin bloqueo diario local' in salida
    assert 'DETENIDO' not in salida
    assert len(list((tmp_path/'preprocesos').glob('evaluacion_*_vprueba_k5.csv'))) == 1


def test_csv_anterior_y_nuevo_siguen_leyendose(tmp_path):
    for n, campos in enumerate((ev.CAMPOS_ANTES_CUOTA, ev.CAMPOS), start=1):
        ruta = tmp_path / f'evaluacion_version{n}_k5.csv'
        with ruta.open('w', newline='', encoding='utf-8') as f:
            escritor=csv.DictWriter(f, fieldnames=campos)
            escritor.writeheader()
            escritor.writerow({'id':'q1', 'fecha_utc':NOW.isoformat(),
                               'tokens_totales':'1000', 'modelo':'openai/gpt-oss-20b'})
        assert ev.leer_csv(ruta)[0]['id']=='q1'


def test_registro_nuevo_guarda_cache_y_neto(tmp_path):
    caso = {'id':'demo', 'pregunta_es':'Pregunta', 'ambito_consulta':'predeterminado',
            'respuesta_referencia':'Respuesta', '_evidencias_resueltas':[{'ids_aceptados':['s1']}]}
    resultado = {'Estado':'RespuestaConCitas', 'Modelo':'openai/gpt-oss-20b',
                 'Respuesta':'Respuesta [F1]', 'Fuentes':[{'id':'s1','cita':'F1',
                    'documento':'reglas.pdf','pagina':1}], 'CitasUsadas':['F1'],
                 'UsoTokens':{'total_tokens':1200,'prompt_tokens':1000,
                    'prompt_tokens_details':{'cached_tokens':300}}}
    registro = ev.extraer_fila(caso, resultado)
    assert registro['tokens_totales']=='1200'
    assert registro['tokens_cache']=='300'
    assert registro['tokens_cuota']=='900'
    ruta=tmp_path/'evaluacion_nuevo_v1_k5.csv'
    registro['huella_implementacion']='test'
    ev.guardar_csv(ruta,[registro])
    assert ev.leer_csv(ruta)[0]['tokens_cuota']=='900'
