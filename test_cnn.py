import numpy as np
import torch

from cnn import поток_gpu, устройство, исказить_gpu
from simulator import ИСКАЖЕНИЯ, исказить


def test_искажение_на_gpu_совпадает_с_numpy():
    сигнал = np.exp(2j * np.pi * np.random.default_rng(0).random(8192))
    эталон = исказить(сигнал, *ИСКАЖЕНИЯ["RAT100"], 2000)
    на_gpu = исказить_gpu(torch.as_tensor(сигнал, dtype=torch.complex64, device=устройство), *ИСКАЖЕНИЯ["RAT100"], 2000)
    assert np.abs(на_gpu.cpu().numpy() - эталон).max() < 1e-3


def test_поток_gpu_даёт_нужный_шум():
    сигнал, биты = поток_gpu(torch.ones(1, dtype=torch.complex64, device=устройство), None, 10, 2**18)
    принято = сигнал[0, 128 - 32 : -32] + 1j * сигнал[1, 128 - 32 : -32]
    переданное = ((2 * биты[:, 0] - 1) + 1j * (2 * биты[:, 1] - 1)) / np.sqrt(2)
    мощность_шума = (принято - переданное).abs().pow(2).mean().item()
    assert abs(10 * np.log10(1 / мощность_шума) - 13.0) < 0.1, мощность_шума


if __name__ == "__main__":
    test_искажение_на_gpu_совпадает_с_numpy()
    test_поток_gpu_даёт_нужный_шум()
    print("ok")
