"""
Generador de carga para cualquier servidor con API de OpenAI:
el servidor falso, Ollama (http://localhost:11434/v1) o vLLM (http://host:8000/v1).

Manda solicitudes con llegadas de Poisson a tasa λ; cada una pide razonamiento
con probabilidad p (agregando /think o /no_think al mensaje, como en Qwen3).
Permite un escalón: cambiar λ o p en un instante dado. Guarda un CSV con
las marcas de tiempo de cada solicitud.

Ejemplos:
    # validar el banco contra el servidor falso
    python servidor/generador_carga.py --url http://localhost:8000/v1 --lam 0.5 --p 0.2 --duracion 600

    # prueba del escalón en p sobre Qwen3 pequeño en Ollama
    python servidor/generador_carga.py --url http://localhost:11434/v1 --modelo qwen3:1.7b \
        --lam 0.2 --p 0.1 --p-despues 0.3 --t-escalon 600 --duracion 1200
"""

import argparse
import asyncio
import csv
import random
import time
from pathlib import Path

import httpx

PREGUNTA = "Resume en una frase qué es un sistema de control en lazo cerrado."


async def una_solicitud(cliente: httpx.AsyncClient, url: str, modelo: str, razona: bool, max_tokens: int):
    llegada = time.time()
    marca = "/think" if razona else "/no_think"
    cuerpo = {"model": modelo, "max_tokens": max_tokens,
              "messages": [{"role": "user", "content": f"{PREGUNTA} {marca}"}]}
    try:
        r = await cliente.post(f"{url}/chat/completions", json=cuerpo)
        r.raise_for_status()
        datos = r.json()
        error = ""
    except Exception as e:  # se registra y se sigue: una caída también es dato
        datos, error = {}, repr(e)[:200]
    fin = time.time()
    tiempos = datos.get("x_tiempos", {})
    uso = datos.get("usage", {})
    return {"llegada": llegada, "fin": fin, "latencia": fin - llegada, "razona": int(razona),
            "inicio_servidor": tiempos.get("inicio", ""), "tokens_salida": uso.get("completion_tokens", ""),
            "error": error}


async def principal(a):
    random.seed(a.semilla)
    tareas = []
    t0 = time.time()
    limites = httpx.Limits(max_connections=1000, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=a.timeout, limits=limites) as cliente:
        while (ahora := time.time() - t0) < a.duracion:
            lam = a.lam_despues if (a.lam_despues is not None and ahora >= a.t_escalon) else a.lam
            p = a.p_despues if (a.p_despues is not None and ahora >= a.t_escalon) else a.p
            razona = random.random() < p
            tareas.append(asyncio.create_task(una_solicitud(cliente, a.url, a.modelo, razona, a.max_tokens)))
            await asyncio.sleep(random.expovariate(lam))
        filas = await asyncio.gather(*tareas)
    for f in filas:
        f["llegada"] -= t0
        f["fin"] -= t0
        if f["inicio_servidor"] != "":
            f["inicio_servidor"] -= t0
    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    ok = [f for f in filas if not f["error"]]
    if ok:
        media = sum(f["latencia"] for f in ok) / len(ok)
        print(f"{len(filas)} solicitudes, {len(filas) - len(ok)} con error, latencia media {media:.3f} s -> {salida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--modelo", default="falso")
    ap.add_argument("--lam", type=float, default=0.5, help="solicitudes por segundo")
    ap.add_argument("--p", type=float, default=0.2, help="fracción con razonamiento")
    ap.add_argument("--lam-despues", type=float, default=None)
    ap.add_argument("--p-despues", type=float, default=None)
    ap.add_argument("--t-escalon", type=float, default=float("inf"))
    ap.add_argument("--duracion", type=float, default=600)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--salida", default="resultados/carga.csv")
    asyncio.run(principal(ap.parse_args()))
