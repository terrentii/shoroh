import numpy as np
from scipy.signal import resample

import demo


def test_хэмминг_исправляет_одну_ошибку_в_блоке():
    биты = np.random.default_rng(0).integers(0, 2, 400)
    код = demo.хэмминг(биты)
    код[::7] ^= 1
    assert np.array_equal(demo.хэмминг_декод(код), биты)


def test_два_кадра_с_дрейфом_и_шумом():
    н = demo.Настройки(5000)
    тишина = np.zeros(demo.ЧАСТОТА // 3)
    звук = np.concatenate([тишина, demo.кадр("первое", н), тишина, demo.кадр("второе сообщение", н), тишина]).astype(float)
    дрейф_ppm = -80
    запись = resample(звук, int(round(звук.size * (1 + дрейф_ppm * 1e-6))))
    запись += 0.01 * np.random.default_rng(1).standard_normal(запись.size)
    найдено, _ = demo.декодировать(запись, н)
    assert [текст for текст, *_ in найдено] == ["первое", "второе сообщение"], найдено
    assert abs(найдено[0][1]["дрейф_ppm"] - дрейф_ppm) < 5, найдено[0][1]["дрейф_ppm"]


def test_неполный_кадр_ждёт_продолжения():
    н = demo.Настройки(demo.УЛЬТРАЗВУК)
    звук = np.concatenate([np.zeros(demo.ЧАСТОТА // 3), demo.кадр("ультразвук", н), np.zeros(demo.ЧАСТОТА // 3)]).astype(float)
    половина = звук[: звук.size // 2]
    найдено, дальше = demo.декодировать(половина, н)
    assert найдено == [] and дальше < демо_начало(звук, н)
    найдено, _ = demo.декодировать(звук[дальше:], н)
    assert найдено[0][0] == "ультразвук"


def демо_начало(звук, н):
    return demo.ЧАСТОТА // 3 + н.пауза + 1


def test_через_измеренный_канал_jbl():
    н = demo.Настройки(5000)
    звук = np.concatenate([np.zeros(demo.ЧАСТОТА // 3), demo.кадр(demo.ТЕКСТ, н), np.zeros(demo.ЧАСТОТА // 2)])
    найдено, _ = demo.декодировать(demo.через_канал(звук, "jbl", 20, н), н)
    assert найдено[0][0] == demo.ТЕКСТ
