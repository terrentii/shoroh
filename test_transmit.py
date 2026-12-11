import numpy as np

from simulator import mmse, qpsk_демод
from transmit import ОБУЧАЮЩИХ, кадр, принять, символы


def test_приём_находит_дрейф_и_биты():
    исходный = кадр()
    сжатие = 1.0002
    позиции = np.arange(int(исходный.size / сжатие)) * сжатие - 3000
    запись = 0.3 * np.interp(позиции, np.arange(исходный.size), исходный, left=0, right=0)
    запись += 1e-4 * np.random.default_rng(0).standard_normal(запись.size)
    принято, мощность_шума, дрейф, _ = принять(запись)
    assert abs(дрейф - 1 / сжатие) < 2e-6, дрейф
    символы_, биты = символы()
    ошибки = np.mean(qpsk_демод(mmse(принято, символы_[:ОБУЧАЮЩИХ]))[2 * ОБУЧАЮЩИХ :] != биты[2 * ОБУЧАЮЩИХ :])
    assert ошибки < 1e-4, ошибки
    assert мощность_шума < 1e-3 * np.mean(np.abs(принято) ** 2), мощность_шума


if __name__ == "__main__":
    test_приём_находит_дрейф_и_биты()
    print("ok")
