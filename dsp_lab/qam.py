import numpy as np


def qam_levels(M: int) -> np.ndarray:
    """
    Возвращает ненормированные уровни, используемые в созвездии QAM порядка M
    :param M:
    :return:
    """
    m = int(np.sqrt(M))
    levels = 2 * np.arange(m) - (m - 1)
    return levels


def qam_avg_symbol_energy(M: int):
    """Расчет средней энергии QAM-символа. Используется для нормировки созвездия к единичной энергии"""
    x = qam_levels(M)
    symbols = x - 1j * x.reshape((-1, 1))

    Q = np.real(symbols)
    I = np.imag(symbols)

    E_s = np.sum(Q**2 + I**2) / M

    return E_s


def qam_symbols(M: int, normalize=True):
    """
    Расчет символов созвездия QAM-модуляции порядка M
    :param M: Порядок модуляции
    :param normalize: Если True, то выполняется нормировка созвездия к единичной энергии
    :return:
    """
    x = qam_levels(M)
    constellation = x - 1j * x.reshape((-1, 1))

    if normalize:
        E_s = qam_avg_symbol_energy(M)
        constellation /= E_s

    return constellation


def de2bin(values: np.ndarray, num_bits: int):
    """Перевод массива десятичных чисел в биты"""
    shifts = np.arange(num_bits - 1, -1, -1)
    bits = (values.reshape(-1, 1) >> shifts) & 1
    return bits


def qam_modulate(bits: np.ndarray, M: int) -> np.ndarray:
    E_s = qam_avg_symbol_energy(M)
    levels = qam_levels(M) / E_s
    bits_per_symbol = len(levels)
    pows2 = 2 ** np.arange(bits_per_symbol // 2 - 1, -1, -1)

    IQ_idx = np.sum(bits.reshape((-1, bits_per_symbol // 2)) * pows2, axis=1)
    IQ = levels[IQ_idx]

    symbols = IQ[::2] + 1j * IQ[1::2]

    return symbols




# def qam_gray_map(M: int) -> dict[int, tuple[int, ...]]: ...
# def gray_encode(k: int, nbits: int) -> int: ...
# def gray_decode(g: int, nbits: int) -> int: ...

# def qam_demodulate(symbols: np.ndarray, M: int) -> np.ndarray: ...
# def awgn(symbols: np.ndarray, EsN0_dB: float, rng=None) -> np.ndarray: ...
# def qam_llr(y: np.ndarray, M: int, N0: float) -> np.ndarray: ...
# def evm(y: np.ndarray, ref: np.ndarray) -> float: ...
# def ber(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float: ...