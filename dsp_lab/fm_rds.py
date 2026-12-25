import numpy as np
import scipy.signal as sg
from matplotlib import pyplot as plt

# 0. считываем демодулированный сигнал
demod = np.load("../resource/fm_demod_fs200k.npy")

# f, psd = sg.welch(demod, 200e3, nperseg=4096, noverlap=2048, detrend=False)
# plt.title("Демодулированный ЧМ")
# plt.plot(f, 10 * np.log10(psd + 1e-12))
# plt.show()

# 1. выделяем пилот сигнал 19 кГц
h_pilot = sg.firwin(1501, cutoff=[18600, 19400], pass_zero="bandpass", fs=200e3)

# H = np.fft.fftshift(np.fft.fft(h_pilot, n=int(2**16)))
# f = np.fft.fftshift(np.fft.fftfreq(len(H), 1 / 200e3))
# plt.title("АЧХ фильтра для выделения пилот тона")
# plt.plot(f, 20 * np.log10(np.abs(H)))
# plt.show()

pilot_19k = sg.filtfilt(h_pilot, [1.0], demod)
# f, psd = sg.welch(pilot_19k, 200e3, nperseg=4096, noverlap=2048, detrend=False, return_onesided=False)
# plt.title("Отфильтрованный пилот сигнал")
# plt.plot(f, 10 * np.log10(psd + 1e-12))
# plt.show()

# 2. применяем к пилоту преобразование Гильберта
pilot_19k_ana = sg.hilbert(pilot_19k)
print(f"{pilot_19k_ana.shape=}")
# f, psd = sg.welch(pilot_19k_ana, 200e3, nperseg=4096, noverlap=2048, detrend=False, return_onesided=False)
# plt.title("Аналитечкий пилот сигнал")
# plt.plot(f, 10 * np.log10(psd + 1e-12))
# plt.show()

# 3. возводим аналитеский пилот в куб и получаем 57 кгц
pilot_57k = (pilot_19k_ana / (np.abs(pilot_19k_ana) + 1e-12)) ** 3
# f, psd = sg.welch(pilot_57k, 200e3, nperseg=4096, noverlap=2048, detrend=False, return_onesided=False)
# plt.title("Аналитеский пилот в кубе")
# plt.plot(f, 10 * np.log10(psd + 1e-12))
# plt.show()

# 4. смещаем rds в ноль
rds_bb = demod * np.conj(pilot_57k)
# f, psd = sg.welch(rds_bb, 200e3, nperseg=4096, noverlap=2048, detrend=False, return_onesided=False)
# plt.title("Демодулированный сигнал после смещения на -57 кГц")
# plt.plot(np.fft.fftshift(f), np.fft.fftshift(10 * np.log10(psd + 1e-12)))
# plt.show()

# 5. выделяем RDS
h_rds = sg.firwin(451, 2400, fs=200e3)
# H = np.fft.fftshift(np.fft.fft(h_rds, n=int(2**13)))
# f = np.fft.fftshift(np.fft.fftfreq(len(H), 1 / 200e3))
# plt.title("АЧХ фильтра для выделения RDS")
# plt.plot(f, 20 * np.log10(np.abs(H)))
# plt.show()

rds = sg.filtfilt(h_rds, [1.0], rds_bb)
# f, psd = sg.welch(rds, 200e3, nperseg=4096, noverlap=2048, detrend=False, return_onesided=False)
# plt.title("Отфильтрованный RDS")
# plt.plot(np.fft.fftshift(f), np.fft.fftshift(10 * np.log10(psd + 1e-12)))
# plt.show()

rds = sg.resample_poly(rds, 19, 200)
# f, psd = sg.welch(rds, 19e3, nperseg=512, noverlap=256, detrend=False, return_onesided=False)
# plt.title("Отфильтрованный RDS")
# plt.plot(np.fft.fftshift(f), np.fft.fftshift(10 * np.log10(psd + 1e-12)))
# plt.show()

# компенсация нестабильности упорника pluto
ppm = -17.0
ratio = 1.0 + ppm * 1e-6  # реальная скорость АЦП относительно эталона
t_old = np.arange(len(rds))
t_new = np.arange(0, len(rds) - 1, ratio)
rds = np.interp(t_new, t_old, rds)

# 6. согласованная фильтрация с манчестрским кодом
h_manchester = np.array([1]*8 + [-1]*8)
rds = np.convolve(rds, h_manchester)

m = [np.mean(np.abs(rds[offset::16] ** 2)) for offset in range(16)]
best_offset = np.argmax(m)
print(f"{best_offset=}")

symbols = rds[best_offset::16]

# plt.hist(symbols.real, bins=100)
# plt.show()
#
# plt.figure(figsize=(6, 5))
# plt.hist2d(symbols[:2500].real, symbols[:2500].imag, bins=60, cmap='viridis')
# plt.colorbar(label='Плотность точек')
# plt.title("2D-плотность созвездия RDS (первые 2 сек)")
# plt.xlabel("I")
# plt.ylabel("Q")
# plt.show()




import numpy as np

# 1. Дифференциальное декодирование бит из символов созвездия
raw_bits = (symbols.real > 0).astype(np.uint8)
bits = raw_bits[1:] ^ raw_bits[:-1]

# 2. Точная проверочная матрица H (26x10) для полинома RDS g(x) = 0x5B9
POLY = 0b10110111001  # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
H = np.zeros((26, 10), dtype=np.uint8)
for i in range(26):
    val = 1 << (25 - i)
    for bit in range(25, 9, -1):
        if (val >> bit) & 1:
            val ^= (POLY << (bit - 10))
    for b in range(10):
        H[i, b] = (val >> (9 - b)) & 1

# Эталонные синдромы (равны Offset Words по стандарту IEC 62106)
SYNDROMES = {
    0b0011111100: 'A',  # 0x0FC
    0b0110011000: 'B',  # 0x198
    0b0101101000: 'C',  # 0x168
    0b1101010000: 'Cp',  # 0x350
    0b0110110100: 'D',  # 0x1B4
}

# 3. Вычисляем синдромы для всех 26-битных окон
windows = np.lib.stride_tricks.sliding_window_view(bits, 26)
syn_bits = (windows @ H) % 2
syn_vals = syn_bits @ (1 << np.arange(9, -1, -1))

# 4. Декодер со строгой блочной синхронизацией (исключает ложные срабатывания)
ps_name = [' '] * 8
radio_text = [' '] * 64
synced = False
bad_blocks = 0
last_b = None
last_c = None
valid_blocks = 0

i = 0
while i < len(syn_vals) - 26:
    blk_type = SYNDROMES.get(int(syn_vals[i]))

    # Если ещё не в синхронизации — ждём два валидных блока подряд с шагом 26 бит
    if not synced:
        next_type = SYNDROMES.get(int(syn_vals[i + 26]))
        if blk_type is not None and next_type is not None:
            synced = True
            bad_blocks = 0
        else:
            i += 1
            continue

    # В режиме синхронизации шагаем строго по 26 бит
    if blk_type is not None:
        valid_blocks += 1
        bad_blocks = 0
        word16 = int(bits[i:i + 16] @ (1 << np.arange(15, -1, -1)))

        if blk_type == 'B':
            last_b = word16
        elif blk_type in ('C', 'Cp'):
            last_c = word16
        elif blk_type == 'D' and last_b is not None:
            group_type = (last_b >> 12) & 0x0F
            version_b = (last_b >> 11) & 0x01

            if group_type == 0:
                addr = last_b & 0x03
                c1, c2 = (word16 >> 8) & 0xFF, word16 & 0xFF
                if 32 <= c1 <= 126: ps_name[addr * 2] = chr(c1)
                if 32 <= c2 <= 126: ps_name[addr * 2 + 1] = chr(c2)

            elif group_type == 2 and version_b == 0 and last_c is not None:
                addr = last_b & 0x0F
                chars = [
                    (last_c >> 8) & 0xFF, last_c & 0xFF,
                    (word16 >> 8) & 0xFF, word16 & 0xFF
                ]
                for idx, ch in enumerate(chars):
                    if addr * 4 + idx < 64 and 32 <= ch <= 126:
                        radio_text[addr * 4 + idx] = chr(ch)
            last_b = None
            last_c = None
    else:
        bad_blocks += 1
        last_b = None
        last_c = None
        # Если 4 блока подряд битые — сбрасываем синхронизацию и ищем заново
        if bad_blocks >= 4:
            synced = False
            i += 1
            continue

    i += 26

print(f"Валидных блоков в синхронизации: {valid_blocks}")
print(f"Название станции (PS): '{''.join(ps_name)}'")
print(f"RadioText (RT): '{''.join(radio_text).strip()}'")
