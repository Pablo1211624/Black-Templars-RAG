"""Evaluador único de calidad del RAG: k=5 + Cross-Encoder + multiaspecto.

Banco activo: Backend/evaluacion/BancoPreguntasRAG.json (puede ser 26/45/100 casos).
Resultados: Backend/preprocesos/evaluacion_<huella>_k5.csv (nunca versionar).

Desde Backend/:
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --simular
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --proyecto .. --pausa-segundos 60
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --solo-resumen

Cada versión del banco genera su propio CSV mediante una huella SHA-256; así, al
reemplazar el banco no se mezclan resultados de preguntas anteriores.
El programa NO certifica corrección semántica por tener citas; la revisión humana
se registra en calidad_manual (1 = correcta, completa y respaldada; 0 = fallo).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

K = 5
CANDIDATOS = 50
RERANK_TOP = 30
CAMPOS = (
    'id','categoria','tipo_riesgo','pregunta','ambito','respuesta_referencia','estado','motivo',
    'respuesta_rag','fuentes_enviadas','evidencia_en_fuentes','evidencia_citada',
    'citas_usadas','fuentes_citadas','afirmaciones_evidencia','tokens_totales',
    'modelo','fecha_utc','calidad_manual','observaciones',
    'estrategia_citas','alertas_soporte','sospecha_silenciosa',
)


def leer_csv(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with ruta.open(newline='',encoding='utf-8') as f:
        lector=csv.DictReader(f)
        if lector.fieldnames!=list(CAMPOS):
            raise ValueError('Formato del CSV existente incompatible; haz copia, no lo sobrescribiremos')
        filas=list(lector)
    ids=[x['id'] for x in filas]
    if len(set(ids))!=len(ids):
        raise ValueError('Resultados duplicados, revisar el archivo')
    return filas


def guardar_csv(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True,exist_ok=True)
    path_temporal=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',newline='',dir=ruta.parent,
                                         prefix='.evaluacion_rag_',suffix='.tmp',delete=False) as f:
            path_temporal=Path(f.name)
            escritor=csv.DictWriter(f,fieldnames=CAMPOS)
            escritor.writeheader()
            escritor.writerows(filas)
        os.replace(path_temporal,ruta)
    finally:
        if path_temporal is not None and path_temporal.exists():
            path_temporal.unlink()


def cargar_casos(banco_ruta: Path, vista_ruta: Path) -> tuple[dict, list[dict]]:
    from app.Recuperacion.IndiceChromaLocal import LeerVista
    from app.Procesamiento.EvaluadorRecuperacionRAG import ResolverBanco
    vista=LeerVista(vista_ruta)
    banco=json.loads(banco_ruta.read_text(encoding='utf-8'))
    casos=ResolverBanco(vista,banco)
    if not casos:
        raise ValueError('El banco debe tener al menos una pregunta')
    # Intercalar temas, reproducible entre reanudaciones y sin influencia del usuario.
    aleatorio=random.Random(20261202)
    aleatorio.shuffle(casos)
    return vista, casos


def extraer_fila(caso: dict, resultado: dict) -> dict:
    grupos=[set(e['ids_aceptados']) for e in caso['_evidencias_resueltas']]
    fuentes=resultado.get('Fuentes',[])
    citas=set(resultado.get('CitasUsadas',[]))
    en_fuentes=all(any(f['id'] in g for f in fuentes) for g in grupos)
    citadas=all(any(f['id'] in g and f['cita'] in citas for f in fuentes) for g in grupos)
    usadas=[{'cita':f['cita'],'documento':f['documento'],'pagina':f['pagina'],'id':f['id']}
            for f in fuentes if f['cita'] in citas]
    alertas = resultado.get('AlertasSoporte', [])
    if not isinstance(alertas,list):
        alertas=[]
    # Sospecha: solo una señal para inspección. No determina por sí misma la nota.
    sospecha = (resultado.get('Estado')=='RespuestaConCitas' and
                 (not citadas or bool(alertas)))
    return {
        'id':caso['id'],'categoria':caso.get('categoria','una_fuente'),
        'tipo_riesgo':caso.get('tipo_riesgo','sin_clasificar'),
        'pregunta':caso['pregunta_es'],'ambito':caso['ambito_consulta'],
        'respuesta_referencia':caso['respuesta_referencia'],
        'estado':resultado['Estado'],'motivo':resultado.get('Motivo',''),
        'respuesta_rag':resultado.get('Respuesta',''),
        'fuentes_enviadas':str(resultado.get('FuentesEnviadas',0)),
        'evidencia_en_fuentes':str(int(en_fuentes)),
        'evidencia_citada':str(int(citadas)),
        'citas_usadas':';'.join(sorted(citas)),
        'fuentes_citadas':json.dumps(usadas,ensure_ascii=False),
        'afirmaciones_evidencia':json.dumps(resultado.get('AfirmacionesConEvidencia',[]),ensure_ascii=False),
        'tokens_totales':str((resultado.get('UsoTokens') or {}).get('total_tokens','')),
        'modelo':resultado.get('Modelo',''),
        'fecha_utc':datetime.now(timezone.utc).isoformat(),
        'calidad_manual':'','observaciones':'',
        'estrategia_citas':str(resultado.get('EstrategiaCitas','')),
        'alertas_soporte':json.dumps(alertas,ensure_ascii=False),
        'sospecha_silenciosa':str(int(sospecha)),
    }


def resumen(filas: list[dict], total_banco: int) -> None:
    total=len(filas)
    if total == 0:
        print('Ninguna pregunta evaluada en este banco todavía.')
        return
    buenas=sum(x['estado']=='RespuestaConCitas' for x in filas)
    evid=sum(x['evidencia_en_fuentes']=='1' for x in filas)
    citadas=sum(x['evidencia_citada']=='1' for x in filas)
    aprobadas=sum(x['calidad_manual'].strip()=='1' and x['estado']=='RespuestaConCitas' for x in filas)
    revisadas=sum(x['calidad_manual'].strip() in ('0','1') for x in filas)
    tok=sum(int(x['tokens_totales'] or 0) for x in filas)
    print(f'Evaluación: {total}/{total_banco} terminadas; k=5, Cross-Encoder, multiaspecto')
    print(f'Con citas: {buenas}/{total or 1}; evidencia recuperada: {evid}/{total or 1}; referencia citada: {citadas}/{total or 1}')
    sospechosos=sum(x.get('sospecha_silenciosa')=='1' for x in filas)
    errores_por_motivo={}
    for x in filas:
        if x['estado'] != 'RespuestaConCitas':
            key = f"{x['estado']}:{x.get('motivo') or 'sin_motivo'}"
            errores_por_motivo[key] = errores_por_motivo.get(key,0)+1
    print(f'Sospechosas pese a tener citas: {sospechosos}/{total}; desglose de rechazos: {errores_por_motivo}')
    for riesgo in sorted({r.get('tipo_riesgo','') for r in filas}):
        subset = [r for r in filas if r.get('tipo_riesgo','') == riesgo]
        con_citas = sum(r['estado']=='RespuestaConCitas' for r in subset)
        sospecha_categoria = sum(r.get('sospecha_silenciosa')=='1' for r in subset)
        print(f'  {riesgo:18} {len(subset):3} casos, {con_citas:3} con citas, {sospecha_categoria:3} sospechosos')
    print(f'Calidad manual confirmada: {aprobadas}/{total or 1}; calificados: {revisadas}/{total}; tokens: {tok}')
    minimo=math.ceil(total_banco * .95)
    print(f'Meta para este banco: {minimo}/{total_banco} respuestas correctas y justificadas (>=95%).')
    if total==total_banco and revisadas==total_banco:
        print('Resultado de este conjunto:', '>=95%' if aprobadas>=minimo else '<95%')
    elif total==total_banco:
        print('Falta completar calidad_manual (1=correcta, suficiente y respaldada; 0=otra).')
    print('La aceptación automática y las alertas NO miden exactitud semántica. Solo calidad_manual revisada mide acierto; vigencia externa sin verificar.')


def main():
    p=argparse.ArgumentParser(description='Evaluación de banco activo, k=5, Groq y Cross-Encoder')
    p.add_argument('--proyecto',type=Path,default=Path('..'))
    p.add_argument('--banco',type=Path,default=Path('evaluacion/BancoPreguntasRAG.json'))
    p.add_argument('--vista',type=Path,default=Path('preprocesos/VistaRecuperacionRAG.json'))
    p.add_argument('--salida',type=Path,default=None, help='Sobrescribir la ruta automática del CSV; recomendable solo para informes históricos')
    p.add_argument('--pausa-segundos',type=float,default=60)
    p.add_argument('--simular',action='store_true')
    p.add_argument('--solo-resumen',action='store_true')
    p.add_argument('--limite',type=int,default=0,help='Número de preguntas a ejecutar (0=todas)')
    a=p.parse_args()
    if not 15<=a.pausa_segundos<=3600:
        p.error('La pausa debe estar entre 60 y 3600 segundos')
    if a.limite < 0:
        p.error('--limite no puede ser negativo')
    banco_ruta=a.banco.expanduser().resolve()
    if not banco_ruta.is_file():
        p.error(f'No existe el banco: {banco_ruta}')
    # Identificar el banco por su contenido; no mezclar ejecuciones de bancos diferentes.
    datos_banco=banco_ruta.read_bytes()
    banco_base=json.loads(datos_banco.decode('utf-8'))
    total_banco=len(banco_base.get('Casos', []))
    if not total_banco:
        p.error('El banco no contiene preguntas')
    if a.limite > total_banco:
        p.error(f'--limite no puede superar las {total_banco} preguntas del banco')
    huella=hashlib.sha256(datos_banco).hexdigest()[:12]
    ruta=(a.salida.expanduser().resolve() if a.salida is not None
          else Path('preprocesos') / f'evaluacion_{huella}_k5.csv')
    ruta=ruta.resolve()
    filas=leer_csv(ruta)
    if a.solo_resumen:
        print(f'CSV: {ruta}')
        resumen(filas,total_banco)
        return
    vista,casos=cargar_casos(banco_ruta,a.vista.expanduser().resolve())
    ids={c['id'] for c in casos}
    if any(r['id'] not in ids for r in filas):
        raise ValueError('Hay casos ajenos a este banco en el CSV')
    plan=casos[:a.limite] if a.limite else casos
    hechos={r['id'] for r in filas}
    pendientes=[c for c in plan if c['id'] not in hechos]
    print(f'Plan: {len(plan)} casos; guardados: {len(filas)}; pendientes: {len(pendientes)}')
    if a.simular:
        for n,c in enumerate(plan,1):
            print(f'{n:03}. {c["id"]:19} {c.get("tipo_riesgo",c.get("categoria","")):20} {"HECHA" if c["id"] in hechos else "PENDIENTE"}')
        print('SIMULACIÓN: banco validado; Groq NO llamado, modelos NO cargados.')
        return
    if not pendientes:
        resumen(filas,total_banco)
        return
    if not os.environ.get('GROQ_API_KEY'):
        raise SystemExit('Falta GROQ_API_KEY')
    from app.Generacion.AsistenteRAG import CrearBuscadorReal, ResponderPregunta
    from app.Generacion.ClienteGroq import ClienteGroq
    print('Cargando híbrido + Cross-Encoder + selección por aspectos una sola vez...',flush=True)
    buscador=CrearBuscadorReal(proyecto=a.proyecto.expanduser().resolve(),vista=vista,
                              modo='hibrido',candidatos=CANDIDATOS,usar_reranker=True,
                              rerank_top=RERANK_TOP,usar_multiaspecto=True)
    cliente=ClienteGroq()
    # En reanudaciones inmediatas se conserva el intervalo entre el último resultado y la siguiente llamada.
    ultima=0.0
    if filas:
        try:
            ultima=datetime.fromisoformat(filas[-1]['fecha_utc']).timestamp()
        except (ValueError,KeyError):
            pass
    for numero,c in enumerate(pendientes,1):
        if ultima:
            restante=a.pausa_segundos-(time.time()-ultima)
            if restante>0:
                print(f'Pausa antes de la siguiente llamada: {restante:.0f} segundos...',flush=True)
                time.sleep(restante)
        print(f'[{numero}/{len(pendientes)}] {c["id"]} · k={K}',flush=True)
        try:
            resultado=ResponderPregunta(c['pregunta_es'],buscador=buscador,cliente=cliente,
                                         ambito=c['ambito_consulta'],k=K)
        except KeyboardInterrupt:
            print('Interrumpido. Las filas anteriores quedan guardadas.')
            return
        except Exception as exc:
            print(f'DETENIDO: {type(exc).__name__}: {exc}',flush=True)
            print('No se contabilizó como fallo de calidad. Repite el comando tras resolver el límite/API.')
            raise SystemExit(1) from None
        fila=extraer_fila(c,resultado)
        filas.append(fila)
        guardar_csv(ruta,filas)
        ultima=time.time()
        print(f'  {fila["estado"]}; sospecha={fila["sospecha_silenciosa"]}; evidencia recuperada={fila["evidencia_en_fuentes"]}; '
              f'evidencia citada={fila["evidencia_citada"]}; tokens={fila["tokens_totales"]}',flush=True)
    print(f'CSV: {ruta}')
    resumen(filas,total_banco)

if __name__=='__main__':
    main()
