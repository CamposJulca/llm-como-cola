# llm-como-cola

[![tests](https://github.com/CamposJulca/llm-como-cola/actions/workflows/tests.yml/badge.svg)](https://github.com/CamposJulca/llm-como-cola/actions/workflows/tests.yml)

**Un servidor de modelos de lenguaje es una cola, y regularlo es un problema de control con retardo endógeno.**

Cuando un servidor atiende un LLM (por ejemplo Qwen3-14B con vLLM), las solicitudes hacen fila esperando la GPU. Activar el modo de razonamiento mejora las respuestas pero alarga el servicio, y con él la fila. Si un regulador decide cuánto razonamiento permitir según la latencia que observa, **su propia decisión cambia esa latencia, y además la observa tarde**: una latencia solo se conoce cuando la solicitud termina.

Este repositorio es el **nivel 1** de una maqueta en tres niveles: simulación y servidor falso, sin GPU.

![Margen de estabilidad](figuras/e3_margen_estabilidad.png)

## El modelo

```
servicio:   S = s0 (sin razonamiento)   o   s1 (con razonamiento)
actuador:   p = fracción de solicitudes con razonamiento
utilización: ρ = λ E[S]                                   (estable si ρ < 1)
latencia:   W = E[S] + λ E[S²] / (2 (1 − ρ))              (Pollaczek–Khinchine)
regulador:  p(k+1) = p(k) − g (W_obs(k) − W_ref)
sensor:     W_obs(k) = W(k − d),   d ≈ W / T              ← el retardo depende de la latencia
lineal:     δp(k+1) = δp(k) − α δp(k − d),   α = g·dW/dp,   estable si α < 2 cos(dπ/(2d+1))
```

## Resultados (λ = 0,5 solicitudes/s, s0 = 0,5 s, s1 = 3 s)

**e1 · Lazo abierto.** El simulador por eventos reproduce Pollaczek–Khinchine (error < 1,5 % hasta ρ ≈ 0,7; cerca de la saturación queda hasta 5 % abajo, porque ahí la corrida tendría que ser mucho más larga). La latencia crece y es convexa en p, y se satura en p = 0,6.

**e2 · Escalón en p.** El mismo escalón de 0,1 en p sube la latencia 0,7 s cerca de p = 0,1 y 1,0 s cerca de p = 0,2, y además tarda más (τ ≈ 10 s contra 14 s). K depende del punto de operación.

> Nota: K medido por ventanas de tiempo queda ~10 % bajo la secante teórica, porque promediar por tiempo pesa menos las ráfagas, que son las que más esperan. Promedio por tiempo y promedio por solicitud son cosas distintas.

**e3 · Lazo cerrado.** Ganancia máxima estable según el retardo que supone el análisis:

| W_ref | supone medida instantánea | supone solo servicio | retardo endógeno (con fila) | simulación del lazo |
|---|---|---|---|---|
| 1,8 s | 0,231 | 0,115 | 0,071 | 0,070 |
| 2,2 s | 0,197 | 0,099 | 0,061 | 0,060 |
| 2,8 s | 0,156 | 0,078 | 0,035 | 0,034 |
| 3,2 s | 0,134 | 0,067 | 0,030 | 0,029 |
| 3,8 s | 0,108 | 0,054 | 0,019 | 0,018 |
| 4,2 s | 0,094 | 0,047 | 0,016 | 0,016 |

El análisis lineal **acierta solo si usa el retardo endógeno**, el que incluye la espera en la fila y depende del punto de operación. Ignorar la fila sobreestima el margen entre 1,6 y 6 veces, y el error crece con la carga.

Con llegadas aleatorias (`figuras/e3_lazo_estocastico.png`), la latencia observada es tan ruidosa a esta tasa que el regulador reacciona al ruido incluso con ganancias bajas. Medir bien antes de regular (filtrar o estimar) es parte del problema.

## Repositorio

| Ruta | Contenido |
|---|---|
| `python/teoria.py` | `ModeloMG1` (Pollaczek–Khinchine, ganancia K, punto de operación) y márgenes de estabilidad según el retardo supuesto |
| `python/simulacion.py` | Simulador por eventos orientado a objetos: `Generador`, `Servidor`, `ActuadorFijo`, `Regulador`, `Registro`, `Simulacion`, y `LazoPromedio` (versión determinista del lazo) |
| `python/experimentos.py` | e1, e2 y e3; figuras en `figuras/`, números en `resultados/` |
| `servidor/servidor_falso.py` | Servidor con la API de OpenAI que solo espera s0 o s1, en cola FIFO |
| `servidor/generador_carga.py` | Llegadas de Poisson con escalones contra cualquier API de OpenAI (servidor falso, Ollama, vLLM); guarda un CSV por solicitud |
| `tests/` | 16 pruebas: teoría, simulador contra teoría y resultado central |
| `criterios.md` | Hipótesis y criterios del nivel 2 y 3, fijados antes de medir |

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python python/experimentos.py        # los tres experimentos (~10 s)
pytest tests/

# banco real con el servidor falso
uvicorn servidor.servidor_falso:app --port 8000 &
python servidor/generador_carga.py --url http://localhost:8000/v1 --lam 0.5 --p 0.2 --duracion 600
```

## Los tres niveles

1. **Simulación y servidor falso** (este repositorio): validar el banco de medida contra la teoría.
2. **Un Qwen3 pequeño en CPU con Ollama** (`qwen3:1.7b`): medir s0 y s1 reales; el servicio ya depende de los tokens generados.
   `python servidor/generador_carga.py --url http://localhost:11434/v1 --modelo qwen3:1.7b --lam 0.1 --p 0.2`
3. **Qwen3-14B en GPU con vLLM**: entra el procesamiento por lotes y el límite de memoria del caché KV.

## Contexto

Material de estudio que acompaña mi doctorado en Ingeniería en la Universidad Nacional de Colombia, sobre lazos de control donde el regulador modifica el mismo canal por el que observa. Ver también [delayed-feedback-sim](https://github.com/CamposJulca/delayed-feedback-sim) y [tanque-escalon](https://github.com/CamposJulca/tanque-escalon).

## Licencia

MIT © Cristhiam Daniel Campos Julca
