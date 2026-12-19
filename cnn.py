import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from scipy.signal import fftconvolve

from simulator import ИСКАЖЕНИЯ, ОТВОДОВ, ПЕРЕДИСКРЕТИЗАЦИЯ, ПОЛОСА, СЦЕНАРИИ, dfe, dfe_длинный, исказить, оценить_канал, ber_приёмника, канал_из_их, mmse, принять, qpsk_демод, qpsk_мод, q_теория

устройство = "cuda" if torch.cuda.is_available() else "cpu"
import simulator

# «--первый-луч»: каналы обрезаются с первого значимого отсчёта (simulator.ОБРЕЗКА), файлы получают этот суффикс
СУФФИКС = ""
ЗАДЕРЖКА = ОТВОДОВ // 4
ПОТОКОВ, СИМВОЛОВ = 32, 2**16
ШАГОВ, ПАКЕТ = 60000, 2048
ДИАПАЗОН_ДБ = (0, 35)
ОБНОВЛЯТЬ_КАЖДЫЕ = 2000
ОБУЧЕНИЕ_MMSE = 2**16
ШКАЛА_ДБ = np.arange(0, 31, 3)
ДАЛЬНИЙ = ОТВОДОВ - ЗАДЕРЖКА  # с этого отвода эхо уже не помещается в окно CNN
ОБУЧЕНИЕ_ХВОСТА = 2**14
СЕРИЯ = {
    "без искажений": ("гитара_чисто", None, None),
    "TS 33": ("гитара_ts_g33", "TS33", -44.9),
    "TS 66": ("гитара_ts_g66", "TS66", -29.8),
    "TS 100": ("гитара_ts_g100", "TS100", -14.5),
    "RAT 33": ("гитара_rat_d33", "RAT33", -35.7),
    "RAT 66": ("гитара_rat_d66", "RAT66", -17.2),
    "RAT 100": ("гитара_rat_d100", "RAT100", -13.7),
}


class Приёмник(nn.Module):
    def __init__(self, каналов=64):
        super().__init__()
        слои = [nn.Conv1d(2, каналов, 7, padding=3), nn.GELU()]
        for расширение in (2, 4, 8):
            слои += [nn.Conv1d(каналов, каналов, 7, padding=3 * расширение, dilation=расширение), nn.GELU()]
        self.свёртки = nn.Sequential(*слои)
        self.нелинейный = nn.Linear(каналов * ОТВОДОВ, 2)
        self.линейный = nn.Linear(2 * ОТВОДОВ, 2)

    def forward(self, окна):
        return self.нелинейный(self.свёртки(окна).flatten(1)) + self.линейный(окна.flatten(1))


def поток(канал, искажение, EbN0_дб, символов):
    биты = np.random.randint(0, 2, 2 * символов)
    принято = принять(qpsk_мод(биты), EbN0_дб, 2, канал, искажение, 2000)
    дополнено = np.concatenate([np.zeros(ОТВОДОВ - 1 - ЗАДЕРЖКА), принято, np.zeros(ЗАДЕРЖКА)])
    return дополнено, биты.reshape(-1, 2)


def исказить_gpu(сигнал, насыщение, плавность, несущая):
    n, во_сколько = сигнал.numel(), ПЕРЕДИСКРЕТИЗАЦИЯ
    спектр = torch.fft.fft(сигнал)
    широкий = torch.zeros(n * во_сколько, dtype=сигнал.dtype, device=устройство)
    широкий[: n // 2] = спектр[: n // 2]
    широкий[n // 2 - n :] = спектр[n // 2 :]
    отсчёты = torch.arange(n * во_сколько, device=устройство, dtype=torch.float64)
    фаза = 2 * np.pi * (отсчёты * несущая % (ПОЛОСА * во_сколько)) / (ПОЛОСА * во_сколько)
    сдвиг = torch.polar(torch.ones_like(фаза), фаза).to(сигнал.dtype)
    звук = (torch.fft.ifft(широкий) * во_сколько * сдвиг).real
    звук = звук / torch.sqrt(2 * torch.mean(звук**2))
    звук = звук / (1 + (звук / насыщение).abs() ** (2 * плавность)) ** (1 / (2 * плавность))
    спектр = torch.fft.fft(звук * сдвиг.conj())
    обратно = torch.fft.ifft(torch.cat([спектр[: n // 2], спектр[n // 2 - n :]])) / во_сколько
    return обратно / torch.sqrt(torch.mean(обратно.abs() ** 2))


def поток_gpu(канал, искажение, EbN0_дб, символов, хвост=None):
    биты = torch.randint(0, 2, (символов, 2), device=устройство)
    пары = (2 * биты - 1).float()
    сигнал = символы = torch.complex(пары[:, 0], пары[:, 1]) / np.sqrt(2)
    if искажение:
        сигнал = исказить_gpu(сигнал, *ИСКАЖЕНИЯ[искажение], 2000)
    if канал.numel() > 1:
        длина = символов + канал.numel() - 1
        сигнал = torch.fft.ifft(torch.fft.fft(сигнал, длина) * torch.fft.fft(канал, длина))[:символов]
    шум = torch.complex(torch.randn(символов, device=устройство), torch.randn(символов, device=устройство))
    сигнал = сигнал + np.sqrt(1 / (4 * 10 ** (EbN0_дб / 10))) * шум
    if хвост is not None:
        длина = символов + хвост.numel() - 1
        сигнал = сигнал - torch.fft.ifft(torch.fft.fft(символы, длина) * torch.fft.fft(хвост, длина))[:символов]
    нули = lambda k: torch.zeros(k, dtype=сигнал.dtype, device=устройство)
    дополнено = torch.cat([нули(ОТВОДОВ - 1 - ЗАДЕРЖКА), сигнал, нули(ЗАДЕРЖКА)])
    return torch.stack([дополнено.real, дополнено.imag]), биты.float()


def на_gpu(дополнено):
    return torch.tensor(np.stack([дополнено.real, дополнено.imag]), dtype=torch.float32, device=устройство)


def окна(сигнал, начала):
    return сигнал[:, начала[:, None] + torch.arange(ОТВОДОВ, device=устройство)].permute(1, 0, 2)


def датасет(канал, искажение, диапазон_дб, хвост=None):
    канал = torch.as_tensor(канал, dtype=torch.complex64, device=устройство)
    if хвост is not None:
        хвост = torch.as_tensor(хвост, dtype=torch.complex64, device=устройство)
    сигналы, цели, начала = [], [], []
    for номер in range(ПОТОКОВ):
        сигнал, биты = поток_gpu(канал, искажение, np.random.uniform(*диапазон_дб), СИМВОЛОВ, хвост)
        сдвиг = sum(с.shape[1] for с in сигналы)
        сигналы.append(сигнал)
        цели.append(биты)
        начала.append(сдвиг + torch.arange(СИМВОЛОВ, device=устройство))
    return torch.cat(сигналы, 1), torch.cat(цели), torch.cat(начала)


def обучить(канал, искажение, диапазон_дб=ДИАПАЗОН_ДБ, шагов=ШАГОВ, обновлять_каждые=ОБНОВЛЯТЬ_КАЖДЫЕ, хвост=None):
    модель = Приёмник().to(устройство)
    оптимизатор = torch.optim.Adam(модель.parameters(), 1e-3)
    расписание = torch.optim.lr_scheduler.CosineAnnealingLR(оптимизатор, шагов)
    потери = nn.BCEWithLogitsLoss()
    for шаг in range(шагов):
        if шаг == 0 or обновлять_каждые and шаг % обновлять_каждые == 0:
            сигнал, цели, начала = датасет(канал, искажение, диапазон_дб, хвост)
        выбор = torch.randint(0, начала.numel(), (ПАКЕТ,), device=устройство)
        ошибка = потери(модель(окна(сигнал, начала[выбор])), цели[выбор])
        оптимизатор.zero_grad()
        ошибка.backward()
        оптимизатор.step()
        расписание.step()
        if шаг % 2000 == 0:
            print(f"  шаг {шаг}: потери {ошибка.item():.4f}", flush=True)
    return модель


@torch.no_grad()
def ber_cnn(модель, канал, искажение, EbN0_дб, символов=2**18):
    дополнено, биты = поток(канал, искажение, EbN0_дб, символов)
    сигнал = на_gpu(дополнено)
    решения = torch.cat([модель(окна(сигнал, часть)) > 0 for часть in torch.arange(символов, device=устройство).split(8192)])
    return (решения.cpu().numpy() != биты).mean()


@torch.no_grad()
def решения(модель, принято):
    сигнал = на_gpu(np.concatenate([np.zeros(ОТВОДОВ - 1 - ЗАДЕРЖКА), принято, np.zeros(ЗАДЕРЖКА)]))
    биты = torch.cat([модель(окна(сигнал, часть)) > 0 for часть in torch.arange(принято.size, device=устройство).split(8192)])
    return qpsk_мод(биты.cpu().numpy().astype(int).ravel())


def дальний_хвост(принято, обучение):
    хвост = оценить_канал(принято, обучение)
    хвост[:ДАЛЬНИЙ] = 0
    return хвост


# гибрид: хвост эха за окном CNN вычитается по оценённому линейному каналу и решениям, CNN снимает ближнее эхо и нелинейность
# shortcut: гибрид учится на хвосте, вычтенном по верным символам, а при приёме вычитает по решениям с ошибками; если разрыв велик — учить на решениях базовой CNN
def ber_гибрид(база, гибрид, канал, искажение, EbN0_дб, символов=2**18, проходов=2):
    биты = np.random.randint(0, 2, 2 * (ОБУЧЕНИЕ_ХВОСТА + символов))
    символы_ = qpsk_мод(биты)
    принято = принять(символы_, EbN0_дб, 2, канал, искажение, 2000)
    хвост = дальний_хвост(принято, символы_[:ОБУЧЕНИЕ_ХВОСТА])
    оценка = решения(база, принято)
    for _ in range(проходов):
        оценка[:ОБУЧЕНИЕ_ХВОСТА] = символы_[:ОБУЧЕНИЕ_ХВОСТА]
        оценка = решения(гибрид, принято - fftconvolve(оценка, хвост)[: принято.size])
    return np.mean(qpsk_демод(оценка)[2 * ОБУЧЕНИЕ_ХВОСТА :] != биты[2 * ОБУЧЕНИЕ_ХВОСТА :])


def гибрид(название, шагов=ШАГОВ, шкала=ШКАЛА_ДБ, символов=2**18):
    метка, искажение = СЦЕНАРИИ[название]
    канал = канал_из_их(np.load(f"channels/{метка}.npy"), 192000, 2000)
    символы_ = qpsk_мод(np.random.randint(0, 2, 2 * ОБУЧЕНИЕ_ХВОСТА))
    хвост = дальний_хвост(принять(символы_, 30, 2, канал, искажение, 2000), символы_)
    print(название, "гибрид", flush=True)
    модель = обучить(канал, искажение, шагов=шагов, хвост=хвост)
    Path("models").mkdir(exist_ok=True)
    torch.save(модель.state_dict(), f"models/{название}, гибрид.pt")
    база = Приёмник().to(устройство)
    база.load_state_dict(torch.load(f"models/{название}.pt", map_location=устройство))
    точки = [float(ber_гибрид(база, модель, канал, искажение, дб, символов)) for дб in шкала]
    print(f"  QPSK, CNN + вычитание хвоста: {[f'{т:.2g}' for т in точки]}", flush=True)
    файл = Path(f"results/{название}.json")
    кривые = json.loads(файл.read_text()) if файл.exists() else {}
    кривые["QPSK, CNN + вычитание хвоста"] = точки
    файл.write_text(json.dumps(кривые, ensure_ascii=False))
    return точки


def ber_сытый(эквалайзер, канал, искажение, EbN0_дб, символов=2**18):
    биты = np.random.randint(0, 2, 2 * (ОБУЧЕНИЕ_MMSE + символов))
    символы_ = qpsk_мод(биты)
    выровнено = эквалайзер(принять(символы_, EbN0_дб, 2, канал, искажение, 2000), символы_[:ОБУЧЕНИЕ_MMSE])
    return np.mean(qpsk_демод(выровнено)[2 * ОБУЧЕНИЕ_MMSE :] != биты[2 * ОБУЧЕНИЕ_MMSE :])


def сравнить(название, метка, искажение):
    канал = канал_из_их(np.load(f"channels/{метка}.npy"), 192000, 2000)
    print(название, flush=True)
    модель = обучить(канал, искажение)
    Path("models").mkdir(exist_ok=True)
    torch.save(модель.state_dict(), f"models/{название}{СУФФИКС}.pt")
    кривые = {
        "QPSK, CNN": [ber_cnn(модель, канал, искажение, дб) for дб in ШКАЛА_ДБ],
        "QPSK, MMSE (65536 символов обучения)": [ber_сытый(mmse, канал, искажение, дб) for дб in ШКАЛА_ДБ],
        "OFDM, пилоты": [ber_приёмника("OFDM, пилоты", дб, канал, искажение) for дб in ШКАЛА_ДБ],
        "QPSK, DFE": [ber_сытый(dfe, канал, искажение, дб) for дб in ШКАЛА_ДБ],
    }
    plt.figure(figsize=(8, 5))
    plt.semilogy(ШКАЛА_ДБ, q_теория(10 ** (ШКАЛА_ДБ / 10)), "k--", lw=1, label="AWGN, теория")
    for (подпись, точки), стиль in zip(кривые.items(), ("o-", "o--", "s-", "^--")):
        plt.semilogy(ШКАЛА_ДБ, np.maximum(точки, 1e-6), стиль, label=подпись)
        print(f"  {подпись}: {[f'{т:.2g}' for т in точки]}", flush=True)
    plt.ylim(1e-6, 1)
    plt.xlabel("Eb/N0, дБ")
    plt.ylabel("BER")
    plt.title(название)
    plt.grid(which="both", alpha=0.3)
    plt.legend()
    plt.savefig(f"figures/cnn_{название}{СУФФИКС}.png", dpi=150)
    plt.close()
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{название}{СУФФИКС}.json").write_text(json.dumps({к: [float(т) for т in в] for к, в in кривые.items()}, ensure_ascii=False))


def добавить_кривую(ключ, эквалайзер):
    for название, (метка, искажение, *_) in {**СЦЕНАРИИ, **СЕРИЯ}.items():
        файл = Path(f"results/{название}{СУФФИКС}.json")
        if not файл.exists():
            continue
        кривые = json.loads(файл.read_text())
        if ключ not in кривые:
            канал = канал_из_их(np.load(f"channels/{метка}.npy"), 192000, 2000)
            кривые[ключ] = [float(ber_сытый(эквалайзер, канал, искажение, дб)) for дб in ШКАЛА_ДБ]
            файл.write_text(json.dumps(кривые, ensure_ascii=False))
        print(название, [f"{т:.2g}" for т in кривые[ключ]], flush=True)


def сигнал_искажение(искажение, сигнал):
    сигнал = сигнал / np.sqrt(np.mean(np.abs(сигнал) ** 2))
    выход = исказить(сигнал, *ИСКАЖЕНИЯ[искажение], 2000)
    усиление = np.vdot(сигнал, выход) / np.vdot(сигнал, сигнал)
    return 10 * np.log10(np.abs(усиление) ** 2 / np.mean(np.abs(выход - усиление * сигнал) ** 2))


def нужный_snr(точки, цель=1e-3):
    lg = np.log10(np.maximum(точки, 1e-9))
    ниже = np.nonzero(lg <= np.log10(цель))[0]
    if ниже.size == 0 or ниже[0] == 0:
        return np.nan
    i = ниже[0]
    return ШКАЛА_ДБ[i - 1] + (np.log10(цель) - lg[i - 1]) / (lg[i] - lg[i - 1]) * (ШКАЛА_ДБ[i] - ШКАЛА_ДБ[i - 1])


ПРИЁМНИКИ = {"CNN": "QPSK, CNN", "DFE": "QPSK, DFE", "MMSE": "QPSK, MMSE (65536 символов обучения)", "OFDM": "OFDM, пилоты"}


def нужные(название):
    кривые = json.loads(Path(f"results/{название}{СУФФИКС}.json").read_text())
    return {имя: нужный_snr(кривые[ключ]) for имя, ключ in ПРИЁМНИКИ.items()}


def график_серии():
    qpsk = qpsk_мод(np.random.randint(0, 2, 2**17))
    print("| сценарий | SDR QPSK, дБ | CNN | DFE | MMSE | OFDM, пилоты | выигрыш CNN над DFE | над MMSE |")
    print("|---|---|---|---|---|---|---|---|")
    н = нужные("без искажений")
    print(f"| без искажений | ∞ | {н['CNN']:.1f} | {н['DFE']:.1f} | {н['MMSE']:.1f} | {н['OFDM']:.1f} | {н['DFE'] - н['CNN']:.1f} | {н['MMSE'] - н['CNN']:.1f} |")
    _, ось = plt.subplots(figsize=(8, 5))
    for семейство, маркер in (("TS", "o"), ("RAT", "s")):
        точки = []
        for название, (_, искажение, _) in СЕРИЯ.items():
            if not название.startswith(семейство):
                continue
            н, sdr = нужные(название), сигнал_искажение(искажение, qpsk)
            точки.append((sdr, н["DFE"] - н["CNN"], н["MMSE"] - н["CNN"], н["OFDM"] - н["CNN"]))
            print(f"| {название} | {sdr:.1f} | {н['CNN']:.1f} | {н['DFE']:.1f} | {н['MMSE']:.1f} | {н['OFDM']:.1f} | {н['DFE'] - н['CNN']:.1f} | {н['MMSE'] - н['CNN']:.1f} |")
        точки = np.array(точки)
        for столбец, стиль, кто in ((1, "-", "DFE"), (2, "--", "MMSE"), (3, ":", "OFDM")):
            ось.plot(точки[:, 0], точки[:, столбец], маркер + стиль, label=f"{семейство}: выигрыш CNN над {кто}")
    ось.axhline(0, color="k", lw=0.8)
    ось.invert_xaxis()
    ось.set(xlabel="сигнал/искажения для QPSK, дБ (правее — сильнее нелинейность)", ylabel="выигрыш по Eb/N0 при BER 10⁻³, дБ", title="Выигрыш CNN над классическими приёмниками")
    ось.grid(alpha=0.3)
    ось.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"figures/cnn_серия{СУФФИКС}.png", dpi=150)


def классика_серии():
    """Только классические приёмники (без обучения сети): нужный Eb/N0 при старой и новой обрезке канала."""
    print("| сценарий | DFE, пик | DFE, первый луч | MMSE, пик | MMSE, первый луч | OFDM, пик | OFDM, первый луч |")
    print("|---|---|---|---|---|---|---|")
    итог = {}
    for название, (метка, искажение, _) in СЕРИЯ.items():
        строки = {}
        for обрезка in ("пик", "первый"):
            simulator.ОБРЕЗКА = обрезка
            канал = канал_из_их(np.load(f"channels/{метка}.npy"), 192000, 2000)
            строки[обрезка] = {
                "DFE": [float(ber_сытый(dfe, канал, искажение, дб)) for дб in ШКАЛА_ДБ],
                "MMSE": [float(ber_сытый(mmse, канал, искажение, дб)) for дб in ШКАЛА_ДБ],
                "OFDM": [float(ber_приёмника("OFDM, пилоты", дб, канал, искажение)) for дб in ШКАЛА_ДБ],
            }
        итог[название] = строки
        н = {о: {к: нужный_snr(в) for к, в in строки[о].items()} for о in строки}
        print(f"| {название} | " + " | ".join(f"{н['пик'][к]:.1f} | {н['первый'][к]:.1f}" for к in ("DFE", "MMSE", "OFDM")) + " |", flush=True)
    Path("results/классика_первый_луч.json").write_text(json.dumps(итог, ensure_ascii=False))


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    if "--первый-луч" in sys.argv:
        sys.argv.remove("--первый-луч")
        simulator.ОБРЕЗКА = "первый"
        СУФФИКС = " (первый луч)"
    if sys.argv[1:] == ["классика"]:
        классика_серии()
        sys.exit()
    if sys.argv[1:] == ["dfe"]:
        добавить_кривую("QPSK, DFE", dfe)
        график_серии()
    elif sys.argv[1:] == ["гибрид"]:
        for название in ("RAT 100 + Spring", "Spring (линейный)"):
            гибрид(название)
    elif sys.argv[1:] == ["dfe_длинный"]:
        добавить_кривую("QPSK, DFE длинный", dfe_длинный)
    elif sys.argv[1:] == ["серия"]:
        for название, (метка, искажение, _) in СЕРИЯ.items():
            if not Path(f"results/{название}{СУФФИКС}.json").exists():
                сравнить(название, метка, искажение)
        график_серии()
    else:
        for название in sys.argv[1:] or СЦЕНАРИИ:
            сравнить(название, *СЦЕНАРИИ[название])
