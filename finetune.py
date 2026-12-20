"""Дообучение сети на живых записях (Э28): записи _з1.._з3 учат, _з4 проверяет.

    python finetune.py ts100 rat66 rat100

Сеть учится с нуля на сигнале, принятом со стенда (без калибровки), с добавленным шумом до Eb/N0 из диапазона.
Рядом на той же проверочной записи DFE и MMSE, обученные по её первым 65 536 символам (как в transmit.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

import cnn
import transmit as T
from simulator import dfe, mmse, qpsk_демод

ОБУЧАЮЩИЕ, ПРОВЕРОЧНАЯ = (1, 2, 3), 4
ШАГОВ, ОБНОВЛЯТЬ_КАЖДЫЕ = 20000, 500


def запись(метка, зерно):
    T.ЗЕРНО = зерно
    _, звук = wavfile.read(f"data/передача_{метка}_з{зерно}.wav")
    принято, мощность_шума, _, _ = T.принять(звук.astype(float))
    символы_, биты = T.символы()
    # фаза несущей между сеансами уходит (Э29: на 166°), а приёмник знает обучающие символы: поворачиваем запись по ним
    N = T.ОБУЧАЮЩИХ
    фаза = np.angle(np.vdot(символы_[:N], принято[:N]))
    return принято * np.exp(-1j * фаза), мощность_шума, символы_, биты


def с_шумом(принято, мощность_шума, EbN0_дб, гсч):
    зашумлено = T.добавить_шум(принято, мощность_шума, min(EbN0_дб, 99), гсч)
    return принято / np.sqrt(np.mean(np.abs(принято) ** 2)) if зашумлено is None else зашумлено


def учить(метка):
    данные = [запись(метка, з) for з in ОБУЧАЮЩИЕ]
    гсч = np.random.default_rng(0)
    модель = cnn.Приёмник().to(cnn.устройство)
    оптимизатор = torch.optim.Adam(модель.parameters(), 1e-3)
    расписание = torch.optim.lr_scheduler.CosineAnnealingLR(оптимизатор, ШАГОВ)
    потери = torch.nn.BCEWithLogitsLoss()
    for шаг in range(ШАГОВ):
        if шаг % ОБНОВЛЯТЬ_КАЖДЫЕ == 0:
            сигналы, цели, начала = [], [], []
            for принято, мощность_шума, _, биты in данные:
                x = с_шумом(принято, мощность_шума, гсч.uniform(0, 35), гсч)
                дополнено = np.concatenate([np.zeros(cnn.ОТВОДОВ - 1 - cnn.ЗАДЕРЖКА), x, np.zeros(cnn.ЗАДЕРЖКА)])
                начала.append(sum(s.shape[1] for s in сигналы) + torch.arange(x.size, device=cnn.устройство))
                сигналы.append(cnn.на_gpu(дополнено))
                цели.append(torch.tensor(биты.reshape(-1, 2), dtype=torch.float32, device=cnn.устройство))
            сигнал, цели, начала = torch.cat(сигналы, 1), torch.cat(цели), torch.cat(начала)
        выбор = torch.randint(0, начала.numel(), (cnn.ПАКЕТ,), device=cnn.устройство)
        ошибка = потери(модель(cnn.окна(сигнал, начала[выбор])), цели[выбор])
        оптимизатор.zero_grad()
        ошибка.backward()
        оптимизатор.step()
        расписание.step()
        if шаг % 2000 == 0:
            print(f"  шаг {шаг}: потери {ошибка.item():.4f}", flush=True)
    return модель


def проверить(метка, модель):
    принято, мощность_шума, символы_, биты = запись(метка, ПРОВЕРОЧНАЯ)
    данные = биты[2 * T.ОБУЧАЮЩИХ :]
    гсч = np.random.default_rng(1)
    шкала = [дб for дб in cnn.ШКАЛА_ДБ if T.добавить_шум(принято, мощность_шума, дб, гсч) is not None]
    кривые = {"CNN, дообучена на живом": [], "DFE": [], "MMSE": []}
    for дб in шкала:
        x = T.добавить_шум(принято, мощность_шума, дб, гсч)
        кривые["CNN, дообучена на живом"].append(float(np.mean(T.решения_cnn(модель, x) != данные)))
        for имя, эквалайзер in (("DFE", dfe), ("MMSE", mmse)):
            кривые[имя].append(float(np.mean(qpsk_демод(эквалайзер(x, символы_[: T.ОБУЧАЮЩИХ]))[2 * T.ОБУЧАЮЩИХ :] != данные)))
    for имя, точки in кривые.items():
        print(f"  {имя}: {[f'{т:.2g}' for т in точки]}", flush=True)
    return {"шкала": [float(д) for д in шкала], **кривые}


if __name__ == "__main__":
    torch.manual_seed(0)
    суффикс = ""
    if "--смесь" in sys.argv:
        # учить на записях обоих сеансов (з1–з3 и з11), проверять на з12
        sys.argv.remove("--смесь")
        ОБУЧАЮЩИЕ, ПРОВЕРОЧНАЯ, суффикс = (1, 2, 3, 11), 12, "_смесь"
    for метка in sys.argv[1:]:
        print(метка, flush=True)
        модель = учить(метка)
        torch.save(модель.state_dict(), f"models/живое {метка}{суффикс}.pt")
        Path("results").mkdir(exist_ok=True)
        Path(f"results/дообучение_{метка}{суффикс}.json").write_text(json.dumps(проверить(метка, модель), ensure_ascii=False))
