"""Presupuesto preventivo para el RAG local (sin servicios pagos de almacenamiento).

Cuenta TODO el directorio del proyecto: .venv, .git, PDF, JSON, ChromaDB y
cachés que estén dentro de él. No sigue enlaces simbólicos a rutas externas.
5 GB = 5_000_000_000 bytes (límite decimal, deliberadamente conservador).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

LIMITE_BYTES_DEFECTO = 5_000_000_000


def MedirAlmacenamiento(raiz: str | Path, limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict[str, Any]:
    """Mide tamaño lógico de archivos, sin descargar modelos ni crear archivos."""
    raiz = Path(raiz).expanduser().resolve()
    if not raiz.is_dir():
        raise FileNotFoundError(f"Directorio del proyecto inexistente: {raiz}")
    if type(limite_bytes) is not int or limite_bytes < 1:
        raise ValueError("limite_bytes debe ser un entero positivo")
    total = 0
    archivos = 0
    enlaces = 0
    inaccesibles: list[str] = []
    categorias: dict[str, int] = {}
    for directorio, carpetas, nombres in os.walk(raiz, followlinks=False):
        carpeta = Path(directorio)
        # No seguimos symlinks: podrían apuntar a grandes cachés ajenas al proyecto.
        carpetas_validas = []
        for item in carpetas:
            ruta = carpeta / item
            if ruta.is_symlink():
                enlaces += 1
            else:
                carpetas_validas.append(item)
        carpetas[:] = carpetas_validas
        for nombre in nombres:
            ruta = carpeta / nombre
            if ruta.is_symlink():
                enlaces += 1
                continue
            try:
                tamano = ruta.stat().st_size
            except OSError:
                inaccesibles.append(str(ruta.relative_to(raiz)))
                continue
            archivos += 1
            total += tamano
            relativa = ruta.relative_to(raiz)
            categoria = relativa.parts[0] if len(relativa.parts) > 1 else "(raiz)"
            categorias[categoria] = categorias.get(categoria, 0) + tamano
    return {
        "Proyecto": str(raiz),
        "LimiteBytes": limite_bytes,
        "TotalBytes": total,
        "DisponibleBytes": max(limite_bytes - total, 0),
        "PorcentajeUtilizado": round(total / limite_bytes * 100, 3),
        "DentroDelLimite": total <= limite_bytes and not inaccesibles,
        "ArchivosContados": archivos,
        "EnlacesSimbolicosNoSeguidos": enlaces,
        "ArchivosInaccesibles": inaccesibles,
        "PorDirectorioPrincipal": dict(sorted(categorias.items(), key=lambda i: -i[1])),
        "Advertencia": "No incluye cachés alojadas fuera del proyecto ni destinos de enlaces simbólicos. "
                       "Configura la caché de modelos dentro de Backend para contabilizarla.",
    }


def ComprobarPresupuesto(raiz: str | Path, *, reserva_bytes: int = 0,
                         limite_bytes: int = LIMITE_BYTES_DEFECTO) -> dict[str, Any]:
    if type(reserva_bytes) is not int or reserva_bytes < 0:
        raise ValueError("reserva_bytes debe ser >= 0")
    resultado = MedirAlmacenamiento(raiz, limite_bytes)
    if resultado["ArchivosInaccesibles"]:
        raise RuntimeError("No se pudo medir todo el proyecto; se detiene para no exceder el límite")
    if resultado["TotalBytes"] + reserva_bytes > limite_bytes:
        raise RuntimeError(
            f"Presupuesto de 5 GB excedido: {resultado['TotalBytes']:,} bytes existentes "
            f"+ {reserva_bytes:,} bytes reservados > {limite_bytes:,} bytes."
        )
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita el límite local de 5 GB del RAG")
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--limite-gb", type=float, default=5.0)
    args = parser.parse_args()
    if not 0 < args.limite_gb <= 5:
        parser.error("Por seguridad, --limite-gb debe estar entre 0 y 5")
    r = MedirAlmacenamiento(args.proyecto, int(args.limite_gb * 1_000_000_000))
    print(f"Proyecto: {r['Proyecto']}")
    print(f"Uso: {r['TotalBytes'] / 1e9:.3f} GB / {r['LimiteBytes'] / 1e9:.3f} GB")
    print(f"Disponible: {r['DisponibleBytes'] / 1e9:.3f} GB")
    for nombre, tamano in r["PorDirectorioPrincipal"].items():
        print(f"  {nombre}: {tamano / 1e6:.1f} MB")
    if not r["DentroDelLimite"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


