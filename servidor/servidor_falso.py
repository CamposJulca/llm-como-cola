"""
Servidor falso con la misma API de OpenAI que Ollama y vLLM (POST /v1/chat/completions).

No tiene modelo: atiende una solicitud a la vez (cola FIFO) y "piensa" durante
s0 segundos, o s1 si el mensaje pide razonamiento (/think, como en Qwen3).
Sirve para validar el banco de medida contra Pollaczek–Khinchine antes de
apuntar el generador a un modelo real.

    uvicorn servidor.servidor_falso:app --port 8000
    S0=0.5 S1=3.0 uvicorn servidor.servidor_falso:app --port 8000   # tiempos propios
"""

import asyncio
import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

S0 = float(os.environ.get("S0", 0.5))
S1 = float(os.environ.get("S1", 3.0))

app = FastAPI(title="Servidor falso de LLM (cola M/G/1)")
_turno = asyncio.Lock()   # un solo servidor: las solicitudes esperan su turno en orden


class Mensaje(BaseModel):
    role: str
    content: str


class Pedido(BaseModel):
    model: str = "falso"
    messages: list[Mensaje]
    max_tokens: int | None = None


def pide_razonamiento(pedido: Pedido) -> bool:
    ultimo = pedido.messages[-1].content if pedido.messages else ""
    return "/think" in ultimo and "/no_think" not in ultimo


@app.post("/v1/chat/completions")
async def completar(pedido: Pedido):
    llegada = time.time()
    razona = pide_razonamiento(pedido)
    async with _turno:
        inicio = time.time()
        await asyncio.sleep(S1 if razona else S0)
        fin = time.time()
    return {
        "id": "falso",
        "object": "chat.completion",
        "model": pedido.model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        # marcas de tiempo del lado del servidor, para separar espera y servicio
        "x_tiempos": {"llegada": llegada, "inicio": inicio, "fin": fin, "razona": razona},
    }


@app.get("/salud")
async def salud():
    return {"ok": True, "s0": S0, "s1": S1}
