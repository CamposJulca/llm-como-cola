"""
Los tres experimentos del nivel 1 (sin GPU), en el orden de la tesis.

    python python/experimentos.py            # corre los tres y guarda figuras en figuras/
    python python/experimentos.py e1         # solo uno

e1  Lazo abierto estático: latencia contra p. Simulación vs Pollaczek–Khinchine.
e2  Prueba del escalón en p: K y τ en dos puntos de operación.
e3  Lazo cerrado: margen de estabilidad según el retardo que se supone,
    y la versión estocástica (ruido de llegadas).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulacion import ActuadorFijo, Generador, LazoPromedio, Regulador, Servidor, Simulacion
from teoria import SUPUESTOS_DE_RETARDO, ModeloMG1, g_critico

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "figuras"
RES = RAIZ / "resultados"
MODELO = ModeloMG1(lam=0.5, s0=0.5, s1=3.0)
AZUL, NARANJA, ROJO, GRIS = "#1f6fb2", "#e08a1e", "#c62828", "#8a97a3"


def guardar(fig, nombre):
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / nombre, dpi=130)
    plt.close(fig)


def e1():
    ps = np.round(np.arange(0.0, 0.51, 0.05), 3)
    sim = []
    for p in ps:
        r = Simulacion(Generador.constante(MODELO.lam), Servidor(MODELO.s0, MODELO.s1), ActuadorFijo(p)).ejecutar(200_000, semilla=7)
        sim.append(r.latencia_media(desde=2000))
    teo = [MODELO.latencia(p) for p in ps]
    print("e1  p     W teoría   W simulado   error")
    for p, t, s in zip(ps, teo, sim):
        print(f"    {p:.2f}  {t:8.3f}   {s:9.3f}   {100 * (s - t) / t:+6.1f} %")

    fino = np.linspace(0, 0.55, 200)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(fino, [MODELO.latencia(p) for p in fino], color=AZUL, lw=2.5, label="Pollaczek–Khinchine (teoría)")
    ax.plot(ps, sim, "o", color=NARANJA, ms=7, label="simulación por eventos")
    ax.axvline(MODELO.p_maximo_estable(), color=ROJO, ls="--", lw=1)
    ax.text(MODELO.p_maximo_estable() - 0.01, 2, "ρ = 1\nse satura", color=ROJO, ha="right", fontsize=9)
    ax.set_ylim(0, 15)
    ax.set_xlabel("p: fracción de solicitudes con razonamiento")
    ax.set_ylabel("latencia media W [s]")
    ax.set_title("e1 · Lazo abierto: la latencia crece y es convexa en p")
    ax.grid(alpha=0.3); ax.legend()
    guardar(fig, "e1_latencia_vs_p.png")
    return {"p": ps.tolist(), "W_teoria": teo, "W_simulado": sim}


def e2():
    """Escalón en p: ensamble de réplicas, latencia por instante de llegada."""
    resultado = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    t_escalon, t_fin, ancho, reps = 400.0, 800.0, 4.0, 400
    for (p0, p1), color in [((0.1, 0.2), AZUL), ((0.2, 0.3), ROJO)]:
        series = []
        for s in range(reps):
            act = ActuadorFijo(lambda t, a=p0, b=p1: a if t < t_escalon else b)
            r = Simulacion(Generador.constante(MODELO.lam), Servidor(MODELO.s0, MODELO.s1), act).ejecutar(t_fin, semilla=1000 + s)
            t, w = r.serie_por_llegada(ancho, t_fin)
            series.append(w)
        w = np.nanmean(np.array(series), axis=0)
        antes = np.nanmean(w[(t > t_escalon - 150) & (t < t_escalon)])
        despues = np.nanmean(w[(t > t_fin - 150) & (t < t_fin - 20)])
        K = (despues - antes) / (p1 - p0)
        objetivo = antes + 0.632 * (despues - antes)
        cruce = t[(t > t_escalon) & (w >= objetivo)]
        tau = float(cruce[0] - t_escalon) if cruce.size else float("nan")
        resultado[f"{p0}->{p1}"] = {"W_antes": antes, "W_despues": despues, "K": K, "tau_s": tau,
                                    "K_teoria_secante": (MODELO.latencia(p1) - MODELO.latencia(p0)) / (p1 - p0)}
        print(f"e2  p {p0}->{p1}:  W {antes:.2f} -> {despues:.2f} s   K = {K:.1f} s "
              f"(teoría {resultado[f'{p0}->{p1}']['K_teoria_secante']:.1f})   τ ≈ {tau:.0f} s")
        ax.plot(t - t_escalon, w - antes, color=color, lw=2, label=f"p {p0} → {p1}:  K ≈ {K:.1f} s,  τ ≈ {tau:.0f} s")
        ax.axhline(despues - antes, color=color, ls=":", lw=1)
    ax.axvline(0, color=GRIS, ls="--", lw=1)
    ax.set_xlim(-100, t_fin - t_escalon)
    ax.set_xlabel("tiempo desde el escalón [s]")
    ax.set_ylabel("cambio en la latencia [s]")
    ax.set_title("e2 · Mismo escalón en p, distinto punto de operación")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    guardar(fig, "e2_escalon.png")
    return resultado


def e3():
    T = 1.0
    w_refs = [1.8, 2.2, 2.8, 3.2, 3.8, 4.2]
    tabla = []
    print("e3  W_ref   p*     g crítico según el retardo supuesto              simulación (lazo promedio)")
    for w in w_refs:
        p = MODELO.p_para_latencia(w)
        fila = {"W_ref": w, "p": p, **{s: g_critico(MODELO, p, T, s) for s in SUPUESTOS_DE_RETARDO}}
        fila["simulado"] = LazoPromedio(MODELO, 0.05, w, T).g_critico()
        tabla.append(fila)
        print(f"    {w:.1f}   {p:.3f}   instantáneo {fila['instantaneo']:.4f}   solo servicio {fila['solo_servicio']:.4f}   "
              f"endógeno {fila['endogeno']:.4f}   ->  {fila['simulado']:.4f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = [f["W_ref"] for f in tabla]
    ax.plot(x, [f["instantaneo"] for f in tabla], "o--", color=GRIS, label="supone medida instantánea (d = 0)")
    ax.plot(x, [f["solo_servicio"] for f in tabla], "s--", color=NARANJA, label="supone retardo = solo servicio")
    ax.plot(x, [f["endogeno"] for f in tabla], "^-", color=AZUL, lw=2, label="retardo endógeno = latencia con fila")
    ax.plot(x, [f["simulado"] for f in tabla], "x", color=ROJO, ms=11, mew=2.5, label="simulación del lazo")
    ax.set_yscale("log")
    ax.set_xlabel("latencia objetivo W_ref [s]  (punto de operación)")
    ax.set_ylabel("ganancia máxima estable g")
    ax.set_title("e3 · Ignorar la fila sobreestima el margen de estabilidad")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8.5)
    guardar(fig, "e3_margen_estabilidad.png")

    # versión estocástica: dos ganancias, una bajo y otra sobre el límite endógeno en W_ref = 2
    p2 = MODELO.p_para_latencia(2.0)
    g_lim = g_critico(MODELO, p2, T, "endogeno")
    fig, ejes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    estocastico = {}
    for g, color in [(0.4 * g_lim, AZUL), (2.0 * g_lim, ROJO)]:
        reg = Regulador(g, 2.0, T, p0=p2)
        r = Simulacion(Generador.constante(MODELO.lam), Servidor(MODELO.s0, MODELO.s1), reg, T).ejecutar(1500, semilla=3)
        t = np.array([c[0] for c in r.control]); p = np.array([c[1] for c in r.control])
        ejes[0].plot(t, p, color=color, lw=1.2, label=f"g = {g:.3f} ({g / g_lim:.1f}× el límite)")
        ts, w = r.serie_por_llegada(10, 1500)
        ejes[1].plot(ts, w, color=color, lw=1.5)
        estocastico[f"{g / g_lim:.1f}x"] = {"g": g, "desv_p": float(p[300:].std())}
    ejes[0].axhline(p2, color=GRIS, ls="--", lw=1); ejes[1].axhline(2.0, color=GRIS, ls="--", lw=1)
    ejes[0].set_ylabel("p (actuador)"); ejes[1].set_ylabel("latencia [s]\n(media en 10 s)")
    ejes[1].set_xlabel("tiempo [s]"); ejes[0].legend(fontsize=9, loc="upper right")
    ejes[0].set_title("e3 · Lazo cerrado con llegadas aleatorias (W_ref = 2 s)")
    for a in ejes: a.grid(alpha=0.3)
    guardar(fig, "e3_lazo_estocastico.png")
    print(f"e3  estocástico: desviación de p  {estocastico}")
    return {"tabla": tabla, "estocastico": estocastico}


if __name__ == "__main__":
    elegidos = sys.argv[1:] or ["e1", "e2", "e3"]
    RES.mkdir(exist_ok=True)
    for nombre in elegidos:
        datos = globals()[nombre]()
        (RES / f"{nombre}.json").write_text(json.dumps(datos, indent=1, default=float))
    print(f"\nFiguras en {FIG}/ y resultados en {RES}/")
