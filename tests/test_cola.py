"""Pruebas: teoría, simulador contra teoría, y el resultado central del e3."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from simulacion import ActuadorFijo, Generador, LazoPromedio, Servidor, Simulacion  # noqa: E402
from teoria import ModeloMG1, alpha_critico, g_critico, retardo_en_pasos  # noqa: E402

M = ModeloMG1(lam=0.5, s0=0.5, s1=3.0)


# --- Teoría: los números de la explicación ------------------------------------

@pytest.mark.parametrize("p, w", [(0.1, 1.2), (0.2, 2.0), (0.3, 3.1667)])
def test_pollaczek_khinchine(p, w):
    assert M.latencia(p) == pytest.approx(w, abs=1e-3)


def test_saturacion():
    assert M.p_maximo_estable() == pytest.approx(0.6)
    assert M.latencia(0.61) == float("inf")


def test_ganancia_crece_con_el_punto_de_operacion():
    assert M.ganancia(0.1) < M.ganancia(0.2) < M.ganancia(0.3)


@pytest.mark.parametrize("d, a", [(0, 2.0), (1, 1.0), (2, 0.618034), (4, 0.347296)])
def test_alpha_critico(d, a):
    assert alpha_critico(d) == pytest.approx(a, abs=1e-6)


def test_retardo_sale_de_la_latencia():
    assert retardo_en_pasos(M.latencia(0.2), 1.0) == 2
    assert retardo_en_pasos(M.latencia(0.3), 1.0) == 3


# --- Simulador contra teoría --------------------------------------------------

@pytest.mark.parametrize("p", [0.1, 0.2, 0.3])
def test_simulador_reproduce_pk(p):
    r = Simulacion(Generador.constante(0.5), Servidor(0.5, 3.0), ActuadorFijo(p)).ejecutar(100_000, semilla=1)
    assert r.latencia_media(desde=1000) == pytest.approx(M.latencia(p), rel=0.03)


def test_fifo_y_marcas_de_tiempo():
    r = Simulacion(Generador.constante(0.5), Servidor(0.5, 3.0), ActuadorFijo(0.2)).ejecutar(2000, semilla=2)
    s = r.solicitudes
    assert all(a.fin <= b.inicio + 1e-12 for a, b in zip(s, s[1:]))   # uno a la vez, en orden
    assert all(x.espera >= 0 and x.latencia >= x.espera for x in s)


# --- Resultado central (e3) ---------------------------------------------------

def test_analisis_endogeno_acierta():
    p = M.p_para_latencia(2.2)
    simulado = LazoPromedio(M, 0.05, 2.2).g_critico()
    assert simulado == pytest.approx(g_critico(M, p, 1.0, "endogeno"), rel=0.03)


def test_ignorar_la_fila_es_optimista():
    p = M.p_para_latencia(2.2)
    simulado = LazoPromedio(M, 0.05, 2.2).g_critico()
    assert g_critico(M, p, 1.0, "solo_servicio") > 1.5 * simulado
    assert g_critico(M, p, 1.0, "instantaneo") > 3.0 * simulado
