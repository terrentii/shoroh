import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile
from scipy.signal import fftconvolve

import cnn
from simulator import ИСКАЖЕНИЯ, ОТВОДОВ, ПОЛОСА, dfe, mmse, qpsk_демод, qpsk_мод, q_теория, вверх, вниз, исказить, канал_из_их
from sweep import ГРОМКОСТЬ, ЧАСТОТА, импульсная, свип, сыграть_и_записать

ЗЕРНО = 2026
НЕСУЩАЯ = 2000
РАЗ = ЧАСТОТА // ПОЛОСА
ОБУЧАЮЩИХ, ДАННЫХ = 2**16, 2**17
ЗАПАС = 64
ПАУЗА = ЧАСТОТА
ОТВОДЫ_КАЛИБРОВКИ = 9
НАСТРОЙКИ = {
    "чисто": ("без искажений", "гитара_чисто", None),
    "ts100": ("TS 100", "гитара_ts_g100", "TS100"),
    "rat66": ("RAT 66", "гитара_rat_d66", "RAT66"),
    "rat100": ("RAT 100", "гитара_rat_d100", "RAT100"),
}


def символы():
    биты = np.random.default_rng(ЗЕРНО).integers(0, 2, 2 * (ОБУЧАЮЩИХ + ДАННЫХ))
    return qpsk_мод(биты), биты


def несущая(отсчётов):
    return np.exp(2j * np.pi * НЕСУЩАЯ * np.arange(отсчётов) / ЧАСТОТА)


def на_несущую(символы_):
    блок = np.concatenate([np.zeros(ЗАПАС), символы_, np.zeros(ЗАПАС)])
    звук = np.real(вверх(блок, РАЗ) * несущая(блок.size * РАЗ))
    return звук * (ГРОМКОСТЬ / np.sqrt(2)) / np.sqrt(np.mean(звук**2))


def кадр():
    пауза = np.zeros(ПАУЗА)
    return np.concatenate([пауза, свип(ЧАСТОТА), пауза, на_несущую(символы()[0]), пауза, свип(ЧАСТОТА), 2 * пауза]).astype(np.float32)


def с_несущей(звук):
    return вниз(звук * np.conj(несущая(звук.size)), РАЗ)


def принять(запись):
    эталон = свип(ЧАСТОТА)
    длина_блока = (ОБУЧАЮЩИХ + ДАННЫХ + 2 * ЗАПАС) * РАЗ
    между = эталон.size + 2 * ПАУЗА + длина_блока
    их = импульсная(запись, эталон)
    середина = ПАУЗА + между // 2
    первый = np.argmax(np.abs(их[:середина]))
    второй = середина + np.argmax(np.abs(их[середина : запись.size]))
    дрейф = (второй - первый) / между
    позиции = первый + (эталон.size + ПАУЗА + np.arange(длина_блока)) * дрейф
    принято = с_несущей(np.interp(позиции, np.arange(запись.size), запись))[ЗАПАС:-ЗАПАС]
    тишина = запись[: int(0.9 * ПАУЗА) // РАЗ * РАЗ]
    return принято, np.mean(np.abs(с_несущей(тишина)) ** 2), дрейф


def добавить_шум(принято, мощность_шума, EbN0_дб, гсч):
    сигнал = np.mean(np.abs(принято) ** 2) - мощность_шума
    добавка = сигнал / (2 * 10 ** (EbN0_дб / 10)) - мощность_шума
    if добавка < 0:
        return None
    шум = гсч.standard_normal(принято.size) + 1j * гсч.standard_normal(принято.size)
    return (принято + np.sqrt(добавка / 2) * шум) / np.sqrt(сигнал)


def калибровать(принято, эталон_симулятора):
    половина = ОТВОДЫ_КАЛИБРОВКИ // 2
    дополнено = np.concatenate([np.zeros(половина), принято, np.zeros(половина)])
    окна = sliding_window_view(дополнено[: ОБУЧАЮЩИХ + ОТВОДЫ_КАЛИБРОВКИ - 1], ОТВОДЫ_КАЛИБРОВКИ)
    фильтр = np.linalg.lstsq(окна, эталон_симулятора[:ОБУЧАЮЩИХ], rcond=None)[0]
    return fftconvolve(дополнено, фильтр[::-1], "valid")


@torch.no_grad()
def решения_cnn(модель, принято):
    дополнено = np.concatenate([np.zeros(ОТВОДОВ - 1 - cnn.ЗАДЕРЖКА), принято, np.zeros(cnn.ЗАДЕРЖКА)])
    сигнал = cnn.на_gpu(дополнено)
    начала = torch.arange(ОБУЧАЮЩИХ, принято.size, device=cnn.устройство)
    return torch.cat([модель(cnn.окна(сигнал, часть)) > 0 for часть in начала.split(8192)]).cpu().numpy().astype(int).ravel()


def разобрать(метка):
    сценарий, метка_канала, искажение = НАСТРОЙКИ[метка]
    _, запись = wavfile.read(f"data/передача_{метка}.wav")
    принято, мощность_шума, дрейф = принять(запись.astype(float))
    символы_, биты = символы()
    данные = биты[2 * ОБУЧАЮЩИХ :]
    отношение = 10 * np.log10((np.mean(np.abs(принято) ** 2) - мощность_шума) / (2 * мощность_шума))
    print(f"{метка}: дрейф часов {(дрейф - 1) * 1e6:+.1f} ppm, собственный Eb/N0 установки {отношение:.1f} дБ", flush=True)
    канал = канал_из_их(np.load(f"channels/{метка_канала}.npy"), 192000, НЕСУЩАЯ)
    эталон = исказить(символы_, *ИСКАЖЕНИЯ[искажение], НЕСУЩАЯ) if искажение else символы_
    эталон = fftconvolve(эталон, канал)[: эталон.size]
    модель = cnn.Приёмник().to(cnn.устройство)
    модель.load_state_dict(torch.load(f"models/{сценарий}.pt", map_location=cnn.устройство))
    гсч = np.random.default_rng(0)
    кривые = {"QPSK, CNN (обучена в симуляторе)": [], "QPSK, DFE": [], "QPSK, MMSE": []}
    шкала = [дб for дб in cnn.ШКАЛА_ДБ if добавить_шум(принято, мощность_шума, дб, гсч) is not None]
    for дб in шкала:
        зашумлено = добавить_шум(принято, мощность_шума, дб, гсч)
        кривые["QPSK, CNN (обучена в симуляторе)"].append(np.mean(решения_cnn(модель, калибровать(зашумлено, эталон)) != данные))
        for имя, эквалайзер in (("QPSK, DFE", dfe), ("QPSK, MMSE", mmse)):
            кривые[имя].append(np.mean(qpsk_демод(эквалайзер(зашумлено, символы_[:ОБУЧАЮЩИХ]))[2 * ОБУЧАЮЩИХ :] != данные))
    plt.figure(figsize=(8, 5))
    plt.semilogy(шкала, q_теория(10 ** (np.array(шкала) / 10)), "k--", lw=1, label="AWGN, теория")
    for (имя, точки), стиль in zip(кривые.items(), ("o-", "^--", "o:")):
        plt.semilogy(шкала, np.maximum(точки, 1e-6), стиль, label=имя)
        print(f"  {имя}: {[f'{т:.2g}' for т in точки]}", flush=True)
    plt.ylim(1e-6, 1)
    plt.xlabel("Eb/N0, дБ (шум добавлен к живой записи)")
    plt.ylabel("BER")
    plt.title(f"Живая передача: {сценарий}, дрейф {(дрейф - 1) * 1e6:+.1f} ppm")
    plt.grid(which="both", alpha=0.3)
    plt.legend()
    plt.savefig(f"figures/живое_{метка}.png", dpi=150)
    plt.close()
    Path("results").mkdir(exist_ok=True)
    Path(f"results/живое_{метка}.json").write_text(json.dumps({"шкала": [float(д) for д in шкала], "дрейф_ppm": (дрейф - 1) * 1e6, "собственный_EbN0": отношение, **{к: [float(т) for т in в] for к, в in кривые.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    метка = sys.argv[1]
    if "--из-файла" not in sys.argv:
        wavfile.write(f"data/передача_{метка}.wav", ЧАСТОТА, сыграть_и_записать(кадр(), вход=1))
    разобрать(метка)
