import pytest

from tiendasur.evaluacion.medir_topk import aciertos, mrr, puesto
from tiendasur.rag.busqueda import Resultado


def res(documento, seccion):
    return Resultado(documento, "id", "", 0.0, "", seccion, None, None, None)


def test_puesto_de_documento_y_de_seccion():
    r = [res("a", "1"), res("b", "1"), res("b", "2")]
    assert (puesto(r, "b"), puesto(r, "b", "2"), puesto(r, "c")) == (2, 3, None)


def test_aciertos_y_mrr():
    puestos = [1, 4, None]
    assert (aciertos(puestos, 3), aciertos(puestos, 5)) == (1, 2)
    assert mrr(puestos) == pytest.approx((1 + 0.25) / 3)
