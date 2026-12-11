"""
Teoría: el servidor de un modelo de lenguaje como cola M/G/1.

Tiempo de servicio según el modo:
    sin razonamiento: S = s0        con razonamiento: S = s1
    p = fracción de solicitudes con razonamiento  (el ACTUADOR)

    E[S]  = (1-p) s0   + p s1
    E[S²] = (1-p) s0²  + p s1²
    ρ     = λ E[S]                               (estable si ρ < 1)

Latencia total (Pollaczek–Khinchine):
    W = E[S] + λ E[S²] / (2 (1 - ρ))

Lazo cerrado discreto (periodo T) con retardo de observación d ≈ W/T:
    δp(k+1) = δp(k) - α δp(k-d),   α = g K,   K = dW/dp
    estable  <=>  0 < α < 2 cos(dπ / (2d+1))
"""

import math
from dataclasses import dataclass


@dataclass
class ModeloMG1:
    lam: float = 0.5     # solicitudes por segundo
    s0: float = 0.5      # servicio sin razonamiento [s]
    s1: float = 3.0      # servicio con razonamiento [s]

    def media_servicio(self, p: float) -> float:
        return (1 - p) * self.s0 + p * self.s1

    def segundo_momento(self, p: float) -> float:
        return (1 - p) * self.s0 ** 2 + p * self.s1 ** 2

    def utilizacion(self, p: float) -> float:
        return self.lam * self.media_servicio(p)

    def p_maximo_estable(self) -> float:
        """Mayor p con ρ < 1."""
        return (1 / self.lam - self.s0) / (self.s1 - self.s0)

    def espera(self, p: float) -> float:
        rho = self.utilizacion(p)
        if rho >= 1:
            return math.inf
        return self.lam * self.segundo_momento(p) / (2 * (1 - rho))

    def latencia(self, p: float) -> float:
        """W = servicio + espera en fila."""
        return self.media_servicio(p) + self.espera(p)

    def ganancia(self, p: float, h: float = 1e-5) -> float:
        """K = dW/dp en el punto de operación p (derivada numérica centrada)."""
        return (self.latencia(p + h) - self.latencia(p - h)) / (2 * h)

    def p_para_latencia(self, w_ref: float) -> float:
        """Punto de operación: el p que da W = w_ref (bisección; W crece con p)."""
        bajo, alto = 0.0, self.p_maximo_estable() - 1e-9
        for _ in range(100):
            m = 0.5 * (bajo + alto)
            if self.latencia(m) < w_ref:
                bajo = m
            else:
                alto = m
        return 0.5 * (bajo + alto)


def alpha_critico(d: int) -> float:
    """Límite de α para δp(k+1) = δp(k) - α δp(k-d)."""
    return 2 * math.cos(d * math.pi / (2 * d + 1))


def retardo_en_pasos(latencia: float, periodo: float) -> int:
    """El sensor ve una latencia solo cuando la solicitud termina: d ≈ W / T."""
    return max(0, round(latencia / periodo))


SUPUESTOS_DE_RETARDO = {
    "instantaneo": "el sensor ve la latencia al instante (d = 0)",
    "solo_servicio": "el retardo es solo el tiempo de servicio, sin fila (d = E[S]/T)",
    "endogeno": "el retardo es la latencia completa, fila incluida (d = W/T)",
}


def retardo_supuesto(modelo: ModeloMG1, p: float, periodo: float, supuesto: str) -> int:
    if supuesto == "instantaneo":
        return 0
    if supuesto == "solo_servicio":
        return retardo_en_pasos(modelo.media_servicio(p), periodo)
    if supuesto == "endogeno":
        return retardo_en_pasos(modelo.latencia(p), periodo)
    raise ValueError(supuesto)


def g_critico(modelo: ModeloMG1, p: float, periodo: float, supuesto: str = "endogeno") -> float:
    """Ganancia máxima que predice el análisis lineal en p con el retardo que se SUPONE."""
    d = retardo_supuesto(modelo, p, periodo, supuesto)
    return alpha_critico(d) / modelo.ganancia(p)


def g_critico_congelado(modelo: ModeloMG1, p: float, periodo: float) -> float:
    """Compatibilidad: análisis lineal con el retardo endógeno congelado en p."""
    return g_critico(modelo, p, periodo, "endogeno")
