"""
Simulador por eventos del servidor de un modelo de lenguaje (nivel 1: sin GPU).

    Generador  -> llegadas de Poisson con tasa λ(t) (permite escalones)
    Servidor   -> una cola FIFO, un servidor; servicio s0 o s1 según el modo
    Regulador  -> cada T segundos ajusta p con la latencia que OBSERVA
    Registro   -> todas las solicitudes con sus tres marcas de tiempo

El punto clave está en Simulacion.ejecutar: el regulador solo "ve" la latencia
de las solicitudes que ya terminaron, así que observa con un retardo igual a
la propia latencia. Ese es el retardo endógeno.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Solicitud:
    llegada: float
    razona: bool
    inicio: float = 0.0
    fin: float = 0.0

    @property
    def latencia(self) -> float:
        return self.fin - self.llegada

    @property
    def espera(self) -> float:
        return self.inicio - self.llegada


class Generador:
    """Llegadas de Poisson con tasa variable, por adelgazamiento (thinning)."""

    def __init__(self, tasa: Callable[[float], float], tasa_maxima: float):
        self.tasa = tasa
        self.tasa_maxima = tasa_maxima

    @classmethod
    def constante(cls, lam: float) -> "Generador":
        return cls(lambda t: lam, lam)

    def llegadas(self, t_fin: float, rng: np.random.Generator) -> np.ndarray:
        n = rng.poisson(self.tasa_maxima * t_fin * 1.2) + 50
        t = np.cumsum(rng.exponential(1 / self.tasa_maxima, size=n))
        while t[-1] < t_fin:  # por si faltaron
            t = np.concatenate([t, t[-1] + np.cumsum(rng.exponential(1 / self.tasa_maxima, size=n))])
        t = t[t < t_fin]
        aceptar = rng.random(t.size) < np.array([self.tasa(x) for x in t]) / self.tasa_maxima
        return t[aceptar]


class Servidor:
    """Un servidor, cola FIFO. El modo de cada solicitud fija su tiempo de servicio."""

    def __init__(self, s0: float = 0.5, s1: float = 3.0):
        self.s0, self.s1 = s0, s1
        self.libre_desde = 0.0

    def atender(self, sol: Solicitud) -> None:
        sol.inicio = max(sol.llegada, self.libre_desde)
        sol.fin = sol.inicio + (self.s1 if sol.razona else self.s0)
        self.libre_desde = sol.fin


class ActuadorFijo:
    """p constante o con escalones programados (lazo abierto)."""

    def __init__(self, p: Callable[[float], float] | float):
        self.funcion = p if callable(p) else (lambda t, v=p: v)

    def p(self, t: float) -> float:
        return self.funcion(t)


class Regulador:
    """Lazo cerrado: p(k+1) = p(k) - g (W_obs(k) - W_ref), con p en [p_min, p_max]."""

    def __init__(self, g: float, w_ref: float, periodo: float = 1.0, p0: float = 0.2,
                 p_min: float = 0.0, p_max: float = 1.0):
        self.g, self.w_ref, self.periodo = g, w_ref, periodo
        self.valor, self.p_min, self.p_max = p0, p_min, p_max

    def p(self, _t: float) -> float:
        return self.valor

    def actualizar(self, w_observada: float | None) -> None:
        if w_observada is None:   # nadie terminó en este periodo: no hay medida
            return
        self.valor = min(self.p_max, max(self.p_min, self.valor - self.g * (w_observada - self.w_ref)))


@dataclass
class Registro:
    solicitudes: list[Solicitud] = field(default_factory=list)
    control: list[tuple[float, float, float | None]] = field(default_factory=list)  # (t, p, W_obs)

    def arreglos(self):
        s = self.solicitudes
        return (np.array([x.llegada for x in s]), np.array([x.fin for x in s]),
                np.array([x.latencia for x in s]), np.array([x.razona for x in s]))

    def latencia_media(self, desde: float = 0.0) -> float:
        lleg, _, lat, _ = self.arreglos()
        return float(lat[lleg >= desde].mean())

    def serie_por_llegada(self, ancho: float, t_fin: float) -> tuple[np.ndarray, np.ndarray]:
        """Latencia media de las solicitudes que LLEGAN en cada ventana (la salida real de la planta)."""
        lleg, _, lat, _ = self.arreglos()
        bordes = np.arange(0, t_fin + ancho, ancho)
        idx = np.digitize(lleg, bordes) - 1
        media = np.full(len(bordes) - 1, np.nan)
        for i in range(len(bordes) - 1):
            m = idx == i
            if m.any():
                media[i] = lat[m].mean()
        return bordes[:-1] + ancho / 2, media


class Simulacion:
    def __init__(self, generador: Generador, servidor: Servidor, actuador, periodo_control: float = 1.0):
        self.generador, self.servidor, self.actuador = generador, servidor, actuador
        self.periodo = periodo_control

    def ejecutar(self, t_fin: float, semilla: int = 0) -> Registro:
        rng = np.random.default_rng(semilla)
        self.servidor.libre_desde = 0.0
        llegadas = self.generador.llegadas(t_fin, rng)
        sorteo = rng.random(llegadas.size)
        reg = Registro()
        es_lazo_cerrado = isinstance(self.actuador, Regulador)
        proximo_control = self.periodo
        terminadas_pendientes: list[Solicitud] = []   # atendidas, aún no vistas por el sensor
        i = 0
        while i < llegadas.size or proximo_control <= t_fin:
            if i < llegadas.size and llegadas[i] < proximo_control:
                t = llegadas[i]
                sol = Solicitud(llegada=t, razona=bool(sorteo[i] < self.actuador.p(t)))
                self.servidor.atender(sol)
                reg.solicitudes.append(sol)
                terminadas_pendientes.append(sol)
                i += 1
            else:
                t = proximo_control
                # el sensor solo ve las que ya TERMINARON: retardo = su latencia
                vistas = [s for s in terminadas_pendientes if s.fin <= t and s.fin > t - self.periodo]
                terminadas_pendientes = [s for s in terminadas_pendientes if s.fin > t]
                w_obs = float(np.mean([s.latencia for s in vistas])) if vistas else None
                if es_lazo_cerrado:
                    self.actuador.actualizar(w_obs)
                reg.control.append((t, self.actuador.p(t), w_obs))
                proximo_control += self.periodo
                if proximo_control > t_fin and i >= llegadas.size:
                    break
        return reg


class LazoPromedio:
    """
    Versión promedio (determinista) del lazo cerrado, para encontrar la frontera
    de estabilidad sin el ruido de las llegadas:

        W_obs(k) = W( p(k - d(k)) )    con d(k) el menor d tal que W(p(k-d))/T ≲ d
        p(k+1)   = sat[0,1]( p(k) - g (W_obs(k) - W_ref) )

    El retardo d(k) no es fijo: depende de la latencia, que depende de p.
    """

    def __init__(self, modelo, g: float, w_ref: float, periodo: float = 1.0, memoria: int = 40):
        self.m, self.g, self.w_ref, self.T, self.memoria = modelo, g, w_ref, periodo, memoria
        self.p_ref = modelo.p_para_latencia(w_ref)

    def _latencia(self, p: float) -> float:
        return self.m.latencia(min(p, self.m.p_maximo_estable() - 1e-6))

    def ejecutar(self, perturbacion: float, pasos: int = 800) -> np.ndarray:
        hist = [self.p_ref + perturbacion] * self.memoria
        salida = []
        for _ in range(pasos):
            d = self.memoria - 1
            for dd in range(0, self.memoria):
                if round(self._latencia(hist[-1 - dd]) / self.T) <= dd:
                    d = dd
                    break
            w_obs = self._latencia(hist[-1 - d])
            p = min(1.0, max(0.0, hist[-1] - self.g * (w_obs - self.w_ref)))
            hist.append(p)
            hist = hist[-self.memoria:]
            salida.append(p)
        return np.array(salida)

    def es_estable(self, perturbacion: float, tolerancia: float = 1e-3) -> bool:
        p = self.ejecutar(perturbacion)
        return bool(np.max(np.abs(p[-100:] - self.p_ref)) < tolerancia)

    def g_critico(self, perturbacion: float = 0.01, bajo: float = 1e-4, alto: float = 0.5) -> float:
        for _ in range(40):
            medio = 0.5 * (bajo + alto)
            self.g = medio
            if self.es_estable(perturbacion):
                bajo = medio
            else:
                alto = medio
        return bajo
