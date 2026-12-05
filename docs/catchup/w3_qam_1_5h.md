# W3 QAM: сессия на 1,5 часа

**Дата:** 05.12.2026  
**Цель:** закрыть минимальное ядро W3 по QAM: нормировка, Gray, AWGN и BER для 16-QAM.  
**Не цель:** 64-QAM, EVM, LLR, RRC-интеграция.

**Связанные документы:**  
[week_3_plan.md](../plans/week_3_plan.md) · [w2_w3_catchup.md](w2_w3_catchup.md) · [glossary.md](../glossary.md)

---

## Правило сессии

Скелет и тесты — можно. Готовые реализации — нет.

Скелет снимает рутину и оставляет главное: нормировку, Gray, шум и BER. Если реализации написаны заранее, эффект обучения почти исчезает именно в самых важных местах.

---

## План на 1,5 часа

| Время | Что делать | Готово, если |
|---:|---|---|
| 0–10 мин | Исправить нормировку: делить на $\sqrt{E_s}$, а не на $E_s$ | `mean(abs(s)**2) == 1` |
| 10–30 мин | Gray для 16-QAM: map/demap, таблица, проверка соседства | round-trip и Hamming distance = 1 |
| 30–50 мин | AWGN + жёсткий демодулятор | noiseless round-trip, дисперсия шума сходится |
| 50–75 мин | BER 16-QAM vs теория, 4–5 точек по Eb/N0 | кривая в пределах ~0,5 дБ |
| 75–85 мин | График, выводы, parking lot | один график — один вывод |
| 85–90 мин | Commit + карточки QAM/AWGN | карточки обновлены |

Если время кончилось — **не начинать** 64-QAM, EVM и LLR. Это следующие темы, не сегодняшние.

---

## Definition of done

- [ ] `qam_symbols(16)` даёт `mean(abs(s)**2) == 1`.
- [ ] `qam_modulate` для 16-QAM даёт единичную среднюю энергию.
- [ ] Gray map/demap проходит round-trip.
- [ ] У соседних уровней Hamming distance = 1.
- [ ] AWGN даёт дисперсию каждой квадратуры $\approx N_0/2$.
- [ ] Демодуляция без шума возвращает исходные биты.
- [ ] BER 16-QAM в пределах ~0,5 дБ от теории.
- [ ] Один график BER и 3–5 выводов.
- [ ] Карточки QAM и AWGN обновлены.
- [ ] Commit.

---

## Скелет функций

Не переписывать работающие `qam_levels` и `qam_avg_symbol_energy`. Исправить/добавить только это:

```python
# dsp_lab/qam.py

def qam_symbols(M: int, normalize: bool = True):
    # TODO: нормировать на sqrt(E_s), а не на E_s
    raise NotImplementedError

def gray_encode(k: int, nbits: int) -> int:
    # TODO: g = k ^ (k >> 1)
    raise NotImplementedError

def gray_decode(g: int, nbits: int) -> int:
    # TODO: обратное накопление XOR
    raise NotImplementedError

def qam_gray_map(M: int):
    # TODO: независимый Gray по I и Q
    raise NotImplementedError

def qam_modulate(bits, M: int):
    # TODO: bits_per_symbol = log2(M), bits_per_axis = bits_per_symbol // 2
    raise NotImplementedError

def qam_demodulate(symbols, M: int):
    # TODO: ближайшая точка, затем Gray -> биты
    raise NotImplementedError

def awgn(symbols, EsN0_dB: float, rng=None):
    # TODO: sigma = sqrt(1 / (2 * 10**(EsN0_dB/10)))
    raise NotImplementedError

def ber(bits_tx, bits_rx) -> float:
    # TODO: mean(bits_tx != bits_rx)
    raise NotImplementedError
```

---

## Тесты-контракты

Их можно написать до реализации — тогда вечер идёт по принципу «зелёный тест = готово».

```python
def test_qam_symbols_unit_energy():
    s = qam_symbols(16)
    assert np.isclose(np.mean(np.abs(s) ** 2), 1.0)


def test_modulate_average_energy():
    bits = de2bin(np.arange(16), 4).ravel()
    s = qam_modulate(bits, 16)
    assert np.isclose(np.mean(np.abs(s) ** 2), 1.0)


def test_gray_roundtrip():
    for k in range(8):
        assert gray_decode(gray_encode(k, 3), 3) == k


def test_gray_adjacent_one_bit():
    # TODO: для соседних уровней 16-QAM проверить Hamming distance == 1
    ...


def test_awgn_variance():
    # TODO: при Es/N0 = 10 дБ дисперсия каждой квадратуры ~ N0/2 = 0.05
    ...


def test_demod_noiseless():
    bits = de2bin(np.arange(16), 4).ravel()
    assert np.array_equal(qam_demodulate(qam_modulate(bits, 16), 16), bits)
```

---

## Ячейки ноутбука

Не делать 15 ячеек. Достаточно 9:

1. **Markdown:** цель и соглашения: $E_s=1$, MSB first, первые 2 бита — I, последние 2 — Q.
2. **Code:** импорты, `rng`, `M=16`, `bits_per_symbol=4`.
3. **Code:** уровни, энергия, нормировка; проверка `mean(abs(s)**2) == 1`; график созвездия.
4. **Code:** Gray map 16-QAM, таблица «индекс → Gray → уровень», проверка соседства.
5. **Code:** модуляция всех 16 меток, график с подписями бит.
6. **Code:** AWGN при 15 дБ, созвездие до/после.
7. **Code:** демодуляция без шума, BER = 0.
8. **Code:** BER Monte Carlo vs теория, 4–5 точек, $10^5$ бит.
9. **Markdown:** выводы и parking lot.

---

## Теория для 16-QAM

$$
P_b \approx \frac{3}{4}Q\left(\sqrt{\frac{4E_b}{5N_0}}\right)
=0{,}375\,\operatorname{erfc}\left(\sqrt{0{,}4\frac{E_b}{N_0}}\right).
$$

Для QPSK: $P_b=Q\left(\sqrt{2E_b/N_0}\right)$.

---

## Если застрял

| Симптом | Что проверить |
|---|---|
| Средняя энергия 0.1 или 10 | Делишь на $E_s$ вместо $\sqrt{E_s}$; проверь `qam_symbols` и `qam_modulate` |
| Gray-соседство не сходится | Порядок бит, направление map/demap, `g = k ^ (k >> 1)` |
| BER хуже теории на 3–10 дБ | Es/N0 vs Eb/N0, дисперсия шума $N_0/2$, Gray, задержка |
| Демодуляция без шума не round-trip | Перепутаны I/Q или порядок бит |
| Время вышло | Остановиться, записать остаток в parking lot, commit |

---

## Parking lot

- 64-QAM: биты на символ и Gray по трём битам на ось.
- EVM.
- LLR и soft demapping.
- RRC-интеграция.
- Полный BER для 64-QAM.
