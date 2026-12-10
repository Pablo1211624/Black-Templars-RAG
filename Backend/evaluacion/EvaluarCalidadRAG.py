"""Evaluador único de calidad del RAG: k=5 + Cross-Encoder + multiaspecto.

Banco activo: Backend/evaluacion/BancoPreguntasRAG.json (puede ser 26/45/100 casos).
Resultados: Backend/preprocesos/evaluacion_<huella_banco>_v<huella_codigo>_k5.csv (no versionar).

Desde Backend/:
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --simular
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --proyecto .. --pausa-segundos 60
  .venv-rag/bin/python -m evaluacion.EvaluarCalidadRAG --solo-resumen

Se identifica el CSV por el banco Y por el código del backend, para evitar
mezclar generaciones de distintas versiones al reanudar tras un cambio.
La migración de CSV previos NUNCA es automática. --nueva-evaluacion ETIQUETA
abre una ejecución limpia y permite retomarla con la misma etiqueta.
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
import re
import tempfile
import time
from datetime import timedelta

from app.Generacion.PresupuestoGroq import LIMITE_PREGUNTA_DEFECTO

K = 5
CANDIDATOS = 50
RERANK_TOP = 30
CAMPOS_BASE = (
    'id','categoria','tipo_riesgo','pregunta','ambito','respuesta_referencia','estado','motivo',
    'respuesta_rag','fuentes_enviadas','evidencia_en_fuentes','evidencia_citada',
    'citas_usadas','fuentes_citadas','afirmaciones_evidencia','tokens_totales',
    'modelo','fecha_utc','calidad_manual','observaciones',
    'estrategia_citas','alertas_soporte','sospecha_silenciosa',
    'alertas_referencia','fuentes_enviadas_ids','evidencias_referencia_ids',
    'huella_implementacion',
)
CAMPOS_ANTES_CUOTA = CAMPOS_BASE + ('auditoria_semantica', 'respuesta_candidata', 'tokens_adicionales')
# Solo métricas; no se cambia el esquema de las respuestas ni se almacena la API key.
CAMPOS = CAMPOS_ANTES_CUOTA + ('tokens_cache', 'tokens_cuota')
CAMPOS_ANTERIORES = CAMPOS_BASE[:-4]
ARCHIVOS_IMPLEMENTACION = (
    'evaluacion/EvaluarCalidadRAG.py',
    'app/Generacion/AsistenteRAG.py',
    'app/Generacion/ClienteGroq.py',
    'app/Recuperacion/RecuperacionMultiAspecto.py',
    'app/Recuperacion/RecuperadorHibrido.py',
    'app/Recuperacion/ConsultasMultilingue.py',
    'app/Recuperacion/RerankerLocal.py',
)
ARCHIVOS_IMPLEMENTACION_OPCIONALES = (
    'app/Recuperacion/PlanificadorSemantico.py',
    'app/Generacion/VerificadorSemantico.py',
    'app/Generacion/ContratoRespuesta.py',
    'app/Generacion/PresupuestoGroq.py',
)


def huella_implementacion(backend: Path, *, modelo: str = 'openai/gpt-oss-20b',
                           sha_evaluador_compatible: str | None = None) -> str:
    """Evita mezclar ejecuciones con el mismo banco y un backend distinto."""
    h = hashlib.sha256()
    h.update(json.dumps({'k': K, 'candidatos': CANDIDATOS, 'rerank_top': RERANK_TOP,
                         'cross_encoder': True, 'multiaspecto': True,
                         'modelo': modelo}, sort_keys=True).encode())
    for rel in ARCHIVOS_IMPLEMENTACION:
        ruta = backend / rel
        if not ruta.is_file():
            raise ValueError(f'No existe el archivo para identificar la versión: {ruta}')
        h.update(rel.encode('utf-8'))
        if rel == 'evaluacion/EvaluarCalidadRAG.py' and sha_evaluador_compatible:
            h.update(bytes.fromhex(sha_evaluador_compatible))
        else:
            h.update(hashlib.sha256(ruta.read_bytes()).digest())
    for rel in ARCHIVOS_IMPLEMENTACION_OPCIONALES:
        ruta = backend / rel
        h.update(rel.encode('utf-8'))
        h.update(hashlib.sha256(ruta.read_bytes()).digest() if ruta.is_file() else b'ausente')
    return h.hexdigest()[:12]


def _normalizar_hitos(texto: str) -> str:
    """Equivalencias muy limitadas; solo para alertas, no para calificar."""
    import unicodedata
    t = ''.join(c for c in unicodedata.normalize('NFKD', texto.casefold())
                if not unicodedata.combining(c))
    return t.replace('‐','-').replace('‑','-').replace('–','-')


def alertas_comparacion_referencia(pregunta: str, referencia: str,
                                  respuesta: str) -> list[dict]:
    """Discrepancias para inspección humana. Nunca nota automática.

    La referencia NO se incluye en el prompt del RAG; solo se consulta aquí,
    después de generar, para no filtrar las respuestas correctas al modelo.
    """
    import re
    if not respuesta or respuesta.startswith(('Los fragmentos recuperados no',
                                               'Groq devolvió', 'La respuesta omite')):
        return []
    salida: list[dict] = []
    ref, ans = _normalizar_hitos(referencia), _normalizar_hitos(respuesta)
    # Keywords delimitadas entre corchetes: categorías precisas, muy poca
    # ambigüedad comparadas con similitud superficial entre frases enteras.
    habilidades_ref = set(re.findall(r'\[([a-z][a-z0-9_ -]{2,35})\]', ref))
    ausentes = sorted(h for h in habilidades_ref if '[' + h + ']' not in ans and
                     not re.search(r'(?<![a-z0-9])' + re.escape(h) + r'(?![a-z0-9])', ans))
    if ausentes:
        salida.append({'tipo': 'KeywordDeReferenciaNoMencionada', 'detalle': ', '.join(ausentes)})
    # Etiquetas de reglas y facciones relevantes, sin capturar artículos comunes.
    claves = ('marshal', 'chaplain', 'monster', 'vehicle', 'psyker', 'character',
              'support', 'leader', 'fights first', 'precision', 'cleave')
    ausencias = [k for k in claves if re.search(r'(?<![a-z0-9])'+re.escape(k)+r'(?![a-z0-9])', ref)
                 and not re.search(r'(?<![a-z0-9])'+re.escape(k)+r'(?![a-z0-9])', ans)]
    if ausencias:
        salida.append({'tipo':'ConceptoDeReferenciaOmitido', 'detalle':', '.join(ausencias)})
    # Diferencias obvias en la cantidad explícita de objetos (no comparar
    # todos los números: páginas, dados y turnos pueden ser datos distintos).
    patterns = ((r'\b(?:dos|2)\s+unidades\b',r'\b(?:una|1|solo una)\s+(?:sola\s+)?unidad\b'),
                (r'\b(?:dos|2)\s+dados\b',r'\b(?:un|1)\s+dado\b'))
    for esperado, contradicho in patterns:
        if (re.search(esperado,ref) and re.search(contradicho,ans)
            and not re.search(esperado,ans)):
            salida.append({'tipo':'CantidadPosiblementeContradictoria',
                           'detalle':'La respuesta utiliza una cantidad distinta de la referencia.'})
            break
    # Un dado D6 sin modificadores solo puede devolver 1..6. Cuando la respuesta
    # asegura que el propio resultado del D6 puede ser 0, merece revisión.
    if (re.search(r'(?<![a-z0-9])d6(?![a-z0-9])', ref + ' ' + _normalizar_hitos(pregunta))
        and re.search(r'\b(?:0\s*,\s*1\s*,\s*2|(?:de|entre|desde)\s+0\s+(?:a|y|hasta)\s+6)\b', ans)):
        salida.append({'tipo':'RangoDeDadoInconsistente',
                       'detalle':'La respuesta incluye el cero en el resultado de un D6.'})
    return salida


def leer_csv(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with ruta.open(newline='',encoding='utf-8') as f:
        lector=csv.DictReader(f)
        if lector.fieldnames not in (list(CAMPOS), list(CAMPOS_ANTES_CUOTA), list(CAMPOS_BASE), list(CAMPOS_ANTERIORES)):
            raise ValueError('CSV incompatible; no se sobrescribirá')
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


def _entero_no_negativo(valor: object) -> int:
    try:
        if valor is None or isinstance(valor, bool):
            return 0
        numero = int(valor)
        return numero if numero >= 0 else 0
    except (ValueError, TypeError, OverflowError):
        return 0


def _uso_total_y_cache(resultado: dict) -> tuple[int, int]:
    """Usa los tres registros REALES sin duplicar los tokens de auditoría.

    Groq Chat Completions: usage.prompt_tokens_details.cached_tokens. Si no
    existe el campo, la carga cacheada se considera cero (conservador).
    """
    total = 0
    cache = 0
    for clave in ('UsoTokens', 'UsoTokensPlanificador', 'UsoTokensAuditoria'):
        uso = resultado.get(clave) or {}
        if not isinstance(uso, dict):
            continue
        t = _entero_no_negativo(uso.get('total_tokens'))
        detalle = uso.get('prompt_tokens_details') or {}
        if not isinstance(detalle, dict):
            detalle = {}
        c = _entero_no_negativo(detalle.get('cached_tokens'))
        entrada = _entero_no_negativo(uso.get('prompt_tokens'))
        total += t
        cache += min(c, entrada if entrada else t, t)
    # La capa presupuestaria registra tokens aun cuando falta una sección de
    # Usage del asistente; nunca contabilizar por debajo del propio wrapper.
    presupuesto = resultado.get('PresupuestoTokens') or {}
    if isinstance(presupuesto, dict):
        total = max(total, _entero_no_negativo(presupuesto.get('tokens_registrados')))
    return total, min(cache, total)


def extraer_fila(caso: dict, resultado: dict) -> dict:
    total_tokens, tokens_cache = _uso_total_y_cache(resultado)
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
    ref_alertas = alertas_comparacion_referencia(caso['pregunta_es'],
                     caso.get('respuesta_referencia', ''),
                     resultado.get('RespuestaCandidata') or resultado.get('Respuesta', ''))
    # Sospecha: solo una señal para inspección. No determina por sí misma la nota.
    sospecha = (resultado.get('Estado')=='RespuestaRequiereRevision' or
                 (resultado.get('Estado')=='RespuestaConCitas' and
                  (not citadas or bool(alertas) or bool(ref_alertas))))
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
        'tokens_totales':str(total_tokens),
        'tokens_cache':str(tokens_cache),
        'tokens_cuota':str(total_tokens - tokens_cache),
        'modelo':resultado.get('Modelo',''),
        'fecha_utc':datetime.now(timezone.utc).isoformat(),
        'calidad_manual':'','observaciones':'',
        'estrategia_citas':str(resultado.get('EstrategiaCitas','')),
        'alertas_soporte':json.dumps(alertas,ensure_ascii=False),
        'sospecha_silenciosa':str(int(sospecha)),
        'alertas_referencia':json.dumps(ref_alertas,ensure_ascii=False),
        'fuentes_enviadas_ids':';'.join(f['id'] for f in fuentes),
        'evidencias_referencia_ids':json.dumps([sorted(g) for g in grupos],ensure_ascii=False),
        'huella_implementacion':'',
        'auditoria_semantica': json.dumps(resultado.get('AuditoriaSemantica', {}), ensure_ascii=False),
        'respuesta_candidata': resultado.get('RespuestaCandidata', ''),
        'tokens_adicionales': str(sum((resultado.get(key) or {}).get('total_tokens', 0)
                                     for key in ('UsoTokensPlanificador', 'UsoTokensAuditoria'))),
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
    if 'alertas_referencia' in (filas[0] if filas else {}):
        discrep = sum(bool(json.loads(r.get('alertas_referencia') or '[]')) for r in filas)
        print(f'Con discrepancias respecto a la referencia (avisos, no notas): {discrep}/{total}')
    for riesgo in sorted({r.get('tipo_riesgo','') for r in filas}):
        subset = [r for r in filas if r.get('tipo_riesgo','') == riesgo]
        con_citas = sum(r['estado']=='RespuestaConCitas' for r in subset)
        sospecha_categoria = sum(r.get('sospecha_silenciosa')=='1' for r in subset)
        print(f'  {riesgo:18} {len(subset):3} casos, {con_citas:3} con citas, {sospecha_categoria:3} sospechosos')
    print(f'Calidad manual confirmada: {aprobadas}/{total or 1}; calificados: {revisadas}/{total}; tokens: {tok}')
    minimo=math.ceil(total_banco * .90)
    objetivo=math.ceil(total_banco * .95)
    print(f'Mínimo provisional: {minimo}/{total_banco} (90%); objetivo: {objetivo}/{total_banco} (95%).')
    if total==total_banco and revisadas==total_banco:
        print('Resultado de este conjunto:', '>=90%' if aprobadas>=minimo else '<90%')
    elif total==total_banco:
        print('Falta completar calidad_manual (1=correcta, suficiente y respaldada; 0=otra).')
    print('La aceptación automática y las alertas NO miden exactitud semántica. Solo calidad_manual revisada mide acierto; vigencia externa sin verificar.')



def _registros_consumo(carpeta: Path, *, ahora: datetime, modelo: str | None):
    """Lee el histórico una vez; omite copias exactas de una misma ejecución.

    Se distingue un reintento real (marca temporal distinta) de una copia de un
    CSV en historico/. No se reutilizan los tokens_adicionales: ya están
    incluidos en tokens_totales.
    """
    vistos: set[tuple[str, ...]] = set()
    duplicados = 0
    invalidos = 0
    registros: list[tuple[datetime, int, int]] = []
    if not carpeta.is_dir():
        return registros, duplicados, invalidos
    for archivo in carpeta.rglob('evaluacion_*_k5.csv'):
        try:
            with archivo.open(encoding='utf-8-sig', newline='') as f:
                for fila in csv.DictReader(f):
                    try:
                        fecha = datetime.fromisoformat(fila.get('fecha_utc') or '')
                        if fecha.tzinfo is None:
                            invalidos += 1
                            continue
                        fecha = fecha.astimezone(timezone.utc)
                        if fecha > ahora:
                            continue
                        if modelo is not None and fila.get('modelo') and fila.get('modelo') != modelo:
                            continue
                        # CSV históricos sin cache: NO inventar descuentos.
                        bruto = int(fila.get('tokens_totales') or 0)
                        if bruto < 0:
                            invalidos += 1
                            continue
                        cache = max(0, int(fila.get('tokens_cache') or 0))
                        cache = min(cache, bruto)
                        huella = (fecha.isoformat(), fila.get('id') or '',
                                  fila.get('modelo') or '', str(bruto),
                                  fila.get('respuesta_rag') or '')
                        if huella in vistos:
                            duplicados += 1
                            continue
                        vistos.add(huella)
                        registros.append((fecha, bruto, cache))
                    except (ValueError, TypeError):
                        invalidos += 1
        except (OSError, UnicodeError, csv.Error):
            invalidos += 1
    return registros, duplicados, invalidos


def estadisticas_consumo(carpeta: Path, *, ahora: datetime | None = None,
                         modelo: str | None = None) -> dict:
    """Distingue día UTC, día Guatemala y 24 h móviles, total y con descuento.

    Es un contador LOCAL, no la cuota real de Groq. Se respeta el Usage real,
    incluyendo la cache cuando el proveedor la comunica. Nunca se imputa a
    cache lo que el proveedor no informó.
    """
    from zoneinfo import ZoneInfo
    ahora = (ahora or datetime.now(timezone.utc)).astimezone(timezone.utc)
    corte = ahora - timedelta(hours=24)
    hoy_utc = ahora.date()
    zona_gt = ZoneInfo('America/Guatemala')
    hoy_gt = ahora.astimezone(zona_gt).date()
    ventanas = {k: {'bruto': 0, 'cache': 0, 'cuota': 0, 'consultas': 0}
                for k in ('dia_utc', 'dia_guatemala', 'ultimas_24h')}
    registros, duplicados, invalidos = _registros_consumo(carpeta, ahora=ahora,
                                                          modelo=modelo)
    for fecha, bruto, cache in registros:
        periodos = []
        if fecha.date() == hoy_utc:
            periodos.append('dia_utc')
        if fecha.astimezone(zona_gt).date() == hoy_gt:
            periodos.append('dia_guatemala')
        if corte <= fecha <= ahora:
            periodos.append('ultimas_24h')
        for nombre in periodos:
            w = ventanas[nombre]
            w['bruto'] += bruto
            w['cache'] += cache
            w['cuota'] += bruto - cache
            w['consultas'] += 1
    return {**ventanas, 'fecha_utc': hoy_utc.isoformat(),
            'fecha_guatemala': hoy_gt.isoformat(),
            'duplicados_omitidos': duplicados,
            'registros_invalidos': invalidos, 'modelo': modelo}


def tokens_ultimas_24h(carpeta: Path, *, ahora: datetime | None = None) -> int:
    """Compatibilidad con los tests antiguos: total BRUTO de 24h móviles."""
    return estadisticas_consumo(carpeta, ahora=ahora)['ultimas_24h']['bruto']


def tokens_del_dia_utc(carpeta: Path, *, ahora: datetime | None = None,
                        modelo: str | None = None) -> int:
    """Estimación de tokens sujetos a cuota en el día UTC, por modelo."""
    return estadisticas_consumo(carpeta, ahora=ahora, modelo=modelo)['dia_utc']['cuota']


def mostrar_estado_cuota(carpeta: Path, limite: int, *, modelo: str) -> dict:
    datos = estadisticas_consumo(carpeta, modelo=modelo)
    print(f'Groq · resumen LOCAL del modelo {modelo}; no es consulta a Groq Cloud')
    print(f'Día UTC {datos["fecha_utc"]}: ')
    for nombre in ('dia_utc', 'dia_guatemala', 'ultimas_24h'):
        w = datos[nombre]
        titulo = {'dia_utc': 'Día UTC (solo informativo)',
                  'dia_guatemala': f'Día Guatemala ({datos["fecha_guatemala"]})',
                  'ultimas_24h': 'Últimas 24 horas móviles (solo comparación)'}[nombre]
        print(f'  {titulo}: {w["bruto"]:,} totales, {w["cache"]:,} cacheados, '
              f'{w["cuota"]:,} sujetos a cuota, {w["consultas"]} registros')
    restante = max(0, limite - datos['dia_utc']['cuota'])
    print(f'Referencia histórica (NO aplicable): {datos["dia_utc"]["cuota"]:,}/{limite:,}; '
          f'margen teórico: {restante:,} tokens')
    if datos['duplicados_omitidos'] or datos['registros_invalidos']:
        print(f'Copias duplicadas ignoradas: {datos["duplicados_omitidos"]}; '
              f'filas no verificables: {datos["registros_invalidos"]}')
    print('Los CSV anteriores sin datos de cache se cuentan completos. '
          'No se incluyen llamadas externas al evaluador; un HTTP 429 del proveedor prevalece.')
    return datos


def main():
    p=argparse.ArgumentParser(description='Evaluación de banco activo, k=5, Groq y Cross-Encoder')
    p.add_argument('--proyecto',type=Path,default=Path('..'))
    p.add_argument('--banco',type=Path,default=Path('evaluacion/BancoPreguntasRAG.json'))
    p.add_argument('--vista',type=Path,default=Path('preprocesos/VistaRecuperacionRAG.json'))
    p.add_argument('--salida',type=Path,default=None, help='Ruta CSV explícita; los históricos solo se consultan con --solo-resumen')
    p.add_argument('--reanudar-desde',type=Path,default=None,
                   help='Migración EXPLÍCITA de un CSV anterior. No utilizar al evaluar cambios del backend.')
    p.add_argument('--nueva-evaluacion',type=str,default=None,metavar='ETIQUETA',
                   help='Nueva ejecución independiente de todo histórico, por ejemplo cierre_v2; reanuda esa misma ejecución usando la misma etiqueta.')
    p.add_argument('--pausa-segundos',type=float,default=60)
    p.add_argument('--simular',action='store_true')
    p.add_argument('--solo-resumen',action='store_true')
    p.add_argument('--estado-cuota', action='store_true',
                   help='Diagnóstico histórico opcional, solo informativo; nunca bloquea la ejecución')
    p.add_argument('--ventana-cuota', choices=('dia_utc', '24h'), default='dia_utc',
                   help='Compatibilidad con comandos anteriores; sin efecto, no se aplica límite diario local')
    p.add_argument('--limite',type=int,default=0,help='Número de preguntas a ejecutar (0=todas)')
    p.add_argument('--planificador-modelo', action='store_true', help='Solo en preguntas complejas: una llamada extra a Groq')
    p.add_argument('--auditoria-semantica', choices=('no','auto','siempre'), default='auto', help='Segunda lectura semántica: solo casos de riesgo por defecto')
    p.add_argument('--presupuesto-tokens', type=int, default=LIMITE_PREGUNTA_DEFECTO,
                   help='Límite conservador por pregunta, incluyendo auditoría (defecto 4600)')
    p.add_argument('--presupuesto-dia', type=int, default=160000,
                   help='Obsoleto y SIN EFECTO; solo se acepta para no romper comandos anteriores')
    a=p.parse_args()
    if not 60<=a.pausa_segundos<=3600:
        p.error('La pausa debe estar entre 60 y 3600 segundos')
    if a.nueva_evaluacion is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,31}', a.nueva_evaluacion):
            p.error('--nueva-evaluacion solo admite 1-32 caracteres: letras, números, _ y -')
        if a.salida is not None or a.reanudar_desde is not None:
            p.error('--nueva-evaluacion no se combina con --salida ni --reanudar-desde')
    if a.limite < 0:
        p.error('--limite no puede ser negativo')
    if not 1500 <= a.presupuesto_tokens <= 6000:
        p.error('--presupuesto-tokens debe estar entre 1500 y 6000')
    modelo_actual = os.environ.get('GROQ_MODEL') or 'openai/gpt-oss-20b'
    if a.estado_cuota:
        mostrar_estado_cuota(Path('preprocesos').resolve(), a.presupuesto_dia,
                            modelo=modelo_actual)
        print('INFORMATIVO: no se aplica ningún bloqueo diario local.')
        return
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
    backend=Path(__file__).resolve().parents[1]
    modelo_config=(modelo_actual + f'|plan={a.planificador_modelo}'
                   + f'|audit={a.auditoria_semantica}|budget={a.presupuesto_tokens}')
    # Solo parámetros que influyen en generación; el tope diario anterior
    # no forma parte de la identidad de una consulta.
    version=huella_implementacion(backend, modelo=modelo_config)
    # Las etiquetas identifican ejecuciones limpias e independientes del histórico.
    # La misma etiqueta permite reanudar si un proceso o la cuota real se interrumpe.
    sufijo = f'_run{a.nueva_evaluacion}' if a.nueva_evaluacion else ''
    ruta=(a.salida.expanduser().resolve() if a.salida is not None
          else Path('preprocesos') / f'evaluacion_{huella}_v{version}{sufijo}_k5.csv')
    ruta=ruta.resolve()
    filas=leer_csv(ruta)
    if a.reanudar_desde is not None and not ruta.exists() and not a.solo_resumen:
        if not a.reanudar_desde.expanduser().resolve().is_file():
            p.error(f'No existe el CSV de origen: {a.reanudar_desde}')
        # Migrar historiales solo por petición EXPLÍCITA. Una evaluación de un
        # backend modificado debe generar respuestas nuevas, nunca copiar antiguas.
        # El origen permanece intacto y debe pertenecer al mismo banco/modelo.
        posibles=[a.reanudar_desde.expanduser().resolve()]
        for origen in posibles:
            if not origen.is_file():
                continue
            if origen.resolve() == ruta:
                raise ValueError('El CSV de reanudación no debe ser la salida actual.')
            # Verificar la identidad del banco por su SHA-256 y todas las IDs.
            nombre_origen=origen.name
            if not (nombre_origen.startswith(f'evaluacion_{huella}_v')
                    and nombre_origen.endswith('_k5.csv')):
                raise ValueError(f'El CSV de reanudación no pertenece al banco/k=5 actual: {origen}')
            filas_anteriores=leer_csv(origen)
            if not filas_anteriores:
                continue
            version_origen=nombre_origen.split('_v')[-1].removesuffix('_k5.csv').split('_run')[0]
            if any(f.get('huella_implementacion') != version_origen
                   for f in filas_anteriores):
                raise ValueError('La huella interna no coincide con el nombre del CSV de reanudación.')
            casos_banco={caso.get('id') for caso in banco_base['Casos']}
            if any(f['id'] not in casos_banco for f in filas_anteriores):
                raise ValueError('El CSV anterior contiene IDs ajenos al banco; no se migra.')
            if any(f.get('modelo') and f['modelo'] != modelo_actual
                   for f in filas_anteriores):
                raise ValueError('El CSV anterior fue evaluado con otro modelo; no se migra.')
            filas=[{**f, 'huella_implementacion':version}
                   for f in filas_anteriores]
            guardar_csv(ruta, filas)
            print(f'Migración solicitada: {len(filas)} respuestas copiadas '
                  f'de {origen.name}; original conservado.')
            break
    if a.solo_resumen:
        print(f'CSV: {ruta}')
        resumen(filas,total_banco)
        return
    if filas and 'huella_implementacion' not in filas[0]:
        raise ValueError('CSV histórico: solo lectura. Ejecuta sin --salida para un nuevo archivo versionado.')
    if filas and any(r.get('huella_implementacion') != version for r in filas):
        raise ValueError('El CSV contiene resultados de otra versión del código; no mezclar.')
    vista,casos=cargar_casos(banco_ruta,a.vista.expanduser().resolve())
    ids={c['id'] for c in casos}
    if any(r['id'] not in ids for r in filas):
        raise ValueError('Hay casos ajenos a este banco en el CSV')
    plan=casos[:a.limite] if a.limite else casos
    hechos={r['id'] for r in filas}
    pendientes=[c for c in plan if c['id'] not in hechos]
    print(f'CSV: {ruta}')
    print(f'Plan: {len(plan)} casos; guardados: {len(filas)}; pendientes: {len(pendientes)}')
    if a.simular:
        for n,c in enumerate(plan,1):
            print(f'{n:03}. {c["id"]:19} {c.get("tipo_riesgo",c.get("categoria","")):20} {"HECHA" if c["id"] in hechos else "PENDIENTE"}')
        print(f'Configuración: planificador_modelo={a.planificador_modelo}; auditoria_semantica={a.auditoria_semantica}; límite_por_consulta={a.presupuesto_tokens}; sin_bloqueo_diario_local=True')
        print('SIMULACIÓN: banco validado; Groq NO llamado, modelos NO cargados.')
        return
    if not pendientes:
        resumen(filas,total_banco)
        return
    if not os.environ.get('GROQ_API_KEY'):
        raise SystemExit('Falta GROQ_API_KEY')
    print(f'Sin bloqueo diario local. Límite compartido de {a.presupuesto_tokens:,} tokens por pregunta. '
          'Los límites reales de Groq siguen vigentes.', flush=True)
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
                                         ambito=c['ambito_consulta'],k=K,
                                         usar_planificador_modelo=a.planificador_modelo,
                                         auditoria_semantica=a.auditoria_semantica,
                                         limite_tokens_consulta=a.presupuesto_tokens)
        except KeyboardInterrupt:
            print('Interrumpido. Las filas anteriores quedan guardadas.')
            return
        except Exception as exc:
            print(f'DETENIDO: {type(exc).__name__}: {exc}',flush=True)
            print('No se contabilizó como fallo de calidad. Repite el comando tras resolver el límite/API.')
            raise SystemExit(1) from None
        fila=extraer_fila(c,resultado)
        fila['huella_implementacion']=version
        filas.append(fila)
        guardar_csv(ruta,filas)
        ultima=time.time()
        print(f'  {fila["estado"]}; sospecha={fila["sospecha_silenciosa"]}; evidencia recuperada={fila["evidencia_en_fuentes"]}; '
              f'evidencia citada={fila["evidencia_citada"]}; tokens={fila["tokens_totales"]} '
              f'(adicionales={fila["tokens_adicionales"]})',flush=True)
    print(f'CSV: {ruta}')
    resumen(filas,total_banco)

if __name__=='__main__':
    main()
