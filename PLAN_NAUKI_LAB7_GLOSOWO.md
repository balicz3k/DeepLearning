# Lab 7 – plan nauki w trybie głosowym (przed obroną)

Zasady rozmowy: **jedno zadanie naraz**, najpierw *po co*, potem *co w kodzie*, potem *co w outpucie*.
Każdy skrót rozwijamy. Liczby tylko z przeliczonego notatnika (wariant GPU, 9.12).

Cel całego notatnika w jednym zdaniu: **to samo zadanie co w lab 6 (zgadnij następny znak),
ale zamiast sieci rekurencyjnej, która czyta znak po znaku, budujemy mały Transformer,
w którym każdy znak naraz patrzy na wcześniejsze znaki i sam wybiera, które są ważne (uwaga).**

| Krok | Zadanie w notatniku | Czas rozmowy | Status |
|---|---|---|---|
| 1 | Zad. 1 – uwaga na macierzy 4×4 | 5 min (powtórka) | omówione |
| 2 | Zad. 2a–2b – tekst i słownik | 3 min | omówione |
| 3 | Zad. 2c – cel przesunięty o jeden + przerwa | 10 min | |
| 4 | Zad. 2d – kodowanie pozycji | 10 min | |
| 5 | Funkcje pomocnicze + model odniesienia | 5 min | |
| 6 | Zad. 3, część 1 – blok Transformera | 15 min | |
| 7 | Zad. 3, część 2 – cały model, trening, wyniki | 15 min | |
| 8 | Zad. 4a – generowanie tekstu | 10 min | |
| 9 | Zad. 4b – mapa uwagi, sprawdzenie maski | 5 min | |
| 10 | Próbna obrona – 10 pytań | 15 min | |

Razem ok. 1,5 h.

---

## Krok 1. Zad. 1 – uwaga (powtórka)
- **Po co:** sprawdzić sam mechanizm uwagi na zabawkowych danych, zanim wejdzie do modelu.
- **Pojęcie:** każdy znak ma *pytanie* (Q, query), *etykietę* (K, key) i *treść* (V, value).
  Pytanie bieżącego znaku porównujemy z etykietami wcześniejszych → oceny → softmax → procenty →
  mieszamy treści według procentów.
- **Kod:** `scaled_dot_product_attention`: `Q @ Kᵀ / √d` → maska (`-inf` nad przekątną) → `softmax` → `weights @ V`.
  `causal_mask` = `torch.triu(..., diagonal=1)`: `True` nad przekątną = przyszłość.
- **Output:** sumy wierszy = 1, waga przyszłych pozycji = 0.0. Tabela wag: wiersz = kto patrzy, kolumna = na kogo.
- **Pytanie kontrolne:** dlaczego zera są *nad* przekątną?

## Krok 2. Zad. 2a–2b – tekst i słownik
- Jak w lab 6 (to samo czyszczenie), różnice: zostają entery `\n` (szablon każe tylko skrócić puste linie),
  korpus = obie książki, 180 000 znaków.
- **Output:** słownik 54 znaki (lab 6: 53 + znak nowej linii).

## Krok 3. Zad. 2c – cel przesunięty o jeden
- **Po co:** w lab 6 jedno okno = jedno zgadywanie (znak po oknie). Tu jedno okno = **96 zgadywań naraz**:
  na każdej pozycji model zgaduje następny znak.
- **Kod:** `make_language_model_examples`: okno 97 znaków; `X = okno[:-1]`, `y = okno[1:]`; krok 2.
  Podział 90/10 + **przerwa 48 okien** (ceil(96/2)), żeby walidacja nie przeciekła do treningu.
- **Output:** `X (40000, 96)`, `y (40000, 96)`, train 36 000, val 3 952; przykład X `winnie-the-poo…` / y `innie-the-pooh…`.
- **Pytanie kontrolne:** dlaczego przy takim celu maska jest konieczna?

## Krok 4. Zad. 2d – kodowanie pozycji
- **Po co:** uwaga sama nie zna kolejności („kot” i „tok” to dla niej ten sam zbiór liter).
  Do wektora każdego znaku **dodajemy** wektor „jestem na pozycji p”.
- **Kod:** `sinusoidal_positional_encoding`: parzyste wymiary `sin`, nieparzyste `cos`, różne częstotliwości
  (wolne i szybkie fale). `TokenAndPositionEmbedding`: `token_embedding(x) + positional_encoding`.
  `register_buffer` = tabela zapisana w modelu, ale **nieuczona** (stała).
- **Output:** kształt `[1, 96, 96]`; wykres fal i mapa (każda pozycja ma unikalny „wzór”).
- **Pytanie kontrolne:** czym różni się embedding znaków od kodowania pozycji (co się uczy, co nie)?

## Krok 5. Funkcje pomocnicze + model odniesienia
- Jak w lab 6: `perplexity = e^loss`, `count_parameters`, `plot_history`.
- **Model odniesienia:** częstości znaków z treningu → val loss 3,103, perplexity 22,3, accuracy 0,163 (zawsze spacja).

## Krok 6. Zad. 3 – blok Transformera (`TransformerDecoderBlock`)
- **Po co:** jedna „warstwa” Transformera. Model ma dwa takie bloki jeden po drugim.
- **Kod, po kolei w `forward`:**
  1. `causal_mask` – maska z zad. 1.
  2. `nn.MultiheadAttention(96, 4 głowice)` – uwaga z zad. 1, ale Q, K, V robią warstwy z wagami;
     **4 głowice** = 4 niezależne uwagi po 24 liczby, każda może patrzeć na co innego.
  3. **Połączenie rezydualne** `x + attn_out` – do wyniku uwagi dodajemy wejście (nic nie ginie, łatwiejszy trening).
  4. `LayerNorm` – normalizuje każdy wektor (średnia 0, odchylenie 1), stabilizuje trening.
  5. **FFN** (feed-forward network, mała zwykła sieć): `Linear(96→256) → GELU → Linear(256→96)`,
     przerabia każdy znak osobno. Znowu połączenie rezydualne + `LayerNorm`.
- **Pytanie kontrolne:** co robi uwaga, a co FFN? (uwaga: wymiana informacji między znakami; FFN: przeróbka każdego znaku osobno)

## Krok 7. Zad. 3 – cały model, trening, wyniki
- **Model `DecoderOnlyTransformer`:** embedding + pozycje → 2 bloki → `Linear(96 → 54)` = logity **na każdej pozycji**.
  „Decoder-only” = tylko część generująca, z maską, jak GPT.
- **Trening:** `run_epoch` spłaszcza `[batch, 96, 54]` do listy (`reshape(-1, vocab_size)`), żeby cross-entropy
  liczyło błąd na wszystkich pozycjach naraz. `AdamW` (Adam z poprawionym zanikiem wag),
  `clip_grad_norm_(…, 1.0)` – przycinanie gradientu (szablon tego wymaga), najlepsza epoka, czas.
- **Output:** 184 694 parametry, 35,6 s. Najlepsza epoka 4: val loss 1,549, **perplexity 4,70**, val acc 0,553.
  Od 5. epoki **przeuczenie**: train loss spada do 1,02, val loss rośnie do 1,67.
- **Porównanie z lab 6 (ostrożnie):** GRU miał 5,31, ale to nie to samo – inny korpus, a tu błąd uśredniony
  po wszystkich 96 pozycjach (także początkowych, z małym kontekstem).
- **Pytanie kontrolne:** po czym na wykresie widać przeuczenie i co z nim robimy?

## Krok 8. Zad. 4a – generowanie
- **Kod:** `generate_text` – 300 razy: ostatnie 96 znaków → model → **logity z ostatniej pozycji** (`logits[0, -1]`)
  → `sample_from_logits` (temperatura, top-k, losowanie) → doklej znak.
  `@torch.no_grad()` = bez zapisu do gradientów. Start: ostatnie 48 znaków okna walidacyjnego.
- **Output (3 ustawienia z szablonu):** 0,45/5 – poprawne, powtarzalne; 0,65/10 – więcej różnych słów, dialogi;
  0,85/20 – śmiałe, więcej zmyślonych słów. Imiona: piglet, heffalumps, christopher robin, owl.
- **Pytanie kontrolne:** dlaczego bierzemy logity tylko z ostatniej pozycji?

## Krok 9. Zad. 4b – mapa uwagi
- **Kod:** model z `return_attention=True`, rysujemy **ostatni blok, głowicę 0** (mapa 96×96).
  `future_mass` – suma wag nad przekątną we wszystkich blokach i głowicach.
- **Output:** suma 0.000000 → „Maska działa: model nie widzi przyszłości”. Na mapie trójkąt zer nad przekątną.

## Krok 10. Próbna obrona – pytania
1. Czym Transformer różni się od GRU z lab 6?
2. Co to Q, K, V i po co dzielimy przez √d?
3. Po co maska kauzalna i jak ją sprawdziłeś?
4. Po co kodowanie pozycji? Czy się uczy?
5. Co to połączenie rezydualne i LayerNorm?
6. Co robi FFN w bloku?
7. Ile parametrów, ile trwał trening, jaki wynik vs model odniesienia?
8. Czy model się przeucza? Skąd wiesz? Co zrobiłeś?
9. Co zmieniają temperatura i top-k?
10. Co zmieniłeś względem szablonu (wariant GPU, przerwa 48 okien, najlepsza epoka, czyszczenie jak w lab 6)?
