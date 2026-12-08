# Lab 7 – Transformery: materiał do nauki i obrony

Notatnik: `07_pytorch_moje.ipynb` (PyTorch, znakowy decoder-only Transformer na „Winnie-the-Pooh” + „Peter Pan”, RTX 4060, cały notatnik liczy się w kilkadziesiąt sekund).

Jak czytać: **A** – pojęcia, **B** – kod komórka po komórce, **C** – wyniki, **D** – pytania prowadzącego.

---

## A. Pojęcia

**Co robi model.** Tak jak w lab 6: dostaje kawałek tekstu i przewiduje następny znak. Różnica: tu model przewiduje następny znak **dla każdej pozycji naraz**. Wejście `abcde`, cel `bcdef`. Dlatego `X` i `y` mają ten sam kształt (`7000 × 64`).

```
wejście X:  w  i  n  n  i  e  -  t
cel     y:  i  n  n  i  e  -  t  h      ← ta sama sekwencja przesunięta o 1
```

**Self-attention (uwaga do samego siebie).** Każdy znak w sekwencji „rozgląda się” po pozostałych i bierze z nich informację – tyle, ile uzna za ważne. Robi to przez trzy wektory:
- **Q – query, zapytanie**: „czego szukam?”,
- **K – key, klucz**: „co ja oferuję?”,
- **V – value, wartość**: „co przekażę, jeśli ktoś mnie wybierze”.

```
         podobieństwo Q·Kᵀ        softmax           ważona suma
Q ──┐    (kto do kogo pasuje)    (wagi 0–1,        wartości V
    ├──► [ macierz wyników ] ──► sumują się do 1) ──► wyjście
K ──┘                                    │
V ───────────────────────────────────────┘
```

**Skalowanie przez √d.** Iloczyny Q·K rosną z wymiarem wektorów; dzielimy je przez √d, żeby softmax nie był „ostry jak brzytwa” (jedna waga ≈ 1, reszta ≈ 0) i gradienty nie zanikały.

**Maska kauzalna (causal mask).** Model uczy się przewidywać następny znak, więc **nie może widzieć przyszłości**. Maska wstawia −∞ do wyników nad przekątną, a softmax zamienia je na wagę 0.

```
          klucz: 0  1  2  3
zapytanie 0:     ✔  ✖  ✖  ✖      pozycja 0 widzi tylko siebie
          1:     ✔  ✔  ✖  ✖
          2:     ✔  ✔  ✔  ✖
          3:     ✔  ✔  ✔  ✔      ostatnia widzi wszystko wcześniej
```

**Kodowanie pozycji (positional encoding).** Attention samo w sobie nie zna kolejności – „kot zjadł mysz” i „mysz zjadła kota” to dla niego ten sam zbiór znaków. Dlatego do embeddingu każdego znaku dodajemy „odcisk pozycji”: wektor z fal sinus i cosinus o różnych częstotliwościach. Niskie wymiary to szybkie fale (rozróżniają sąsiednie pozycje), wysokie – wolne (rozróżniają daleki kontekst). Wykres w zadaniu 2d pokazuje te fale.

**Wiele głów (multi-head attention).** Zamiast jednego attention liczymy 4 równoległe („głowy”), każda na swoim kawałku wektora. Jedna głowa może patrzeć na poprzedni znak, inna na początek słowa – potem wyniki są sklejane.

**Blok Transformera (decoder).**

```
x ──► [Masked multi-head attention] ──► + x ──► LayerNorm ──► [FFN: Linear→GELU→Linear] ──► + ──► LayerNorm ──► wyjście
 └────────────── połączenie rezydualne ─┘                  └────────── połączenie rezydualne ──┘
```
- **Połączenie rezydualne (residual)**: do wyniku warstwy dodajemy jej wejście. Warstwa uczy się tylko „poprawki”, a gradient ma skrót do wcześniejszych warstw.
- **LayerNorm**: normalizuje każdy wektor (średnia 0, wariancja 1) – stabilizuje trening.
- **FFN**: mała sieć liczona osobno dla każdej pozycji – „przetwarza” to, co attention zebrał.

**Decoder-only.** Model to tylko stos takich bloków z maską (jak GPT), bez części „encoder”. Na końcu warstwa `Linear` daje wynik dla każdego z 49 znaków słownika.

**Perplexity.** Jak w lab 6: e^loss. „Model jest tak niepewny, jakby losował spośród tylu znaków.”

**Generowanie autoregresyjne, temperatura, top-k.** Model przewiduje jeden znak, dokleja go do tekstu i przewiduje kolejny (patrzy na ostatnie 64 znaki). Temperatura < 1 – pewniejsze, powtarzalne wybory; wyższa – więcej losowości i błędów. Top-k – losowanie tylko spośród k najbardziej prawdopodobnych znaków.

**Transformer vs RNN (lab 6).** RNN czyta znak po znaku i niesie jedną „notatkę” (stan ukryty) – daleki kontekst się rozmywa, a obliczeń nie da się zrównoleglić w czasie. Transformer patrzy na wszystkie wcześniejsze pozycje naraz, bezpośrednio – dlatego dobrze się skaluje na GPU i trzyma długi kontekst. Ceną jest koszt attention rosnący z kwadratem długości sekwencji.

---

## B. Kod komórka po komórce

**Zadanie 1 – attention na małych macierzach.** 4 tokeny po 4 liczby, Q = K = V = tokeny (bez uczonych projekcji, żeby zobaczyć sam mechanizm). Funkcja `scaled_dot_product_attention`: `scores = Q @ Kᵀ / √d` → opcjonalnie maska (−∞ nad przekątną) → softmax → `wagi @ V`. Dwie heatmapy: bez maski i z maską. Sprawdzenie: wiersze sumują się do 1, waga przyszłych pozycji = 0.

**Zadanie 2a – tekst.** Wczytanie obu plików, wycięcie licencji Gutenberga (`strip_gutenberg`), małe litery, uporządkowanie spacji i pustych linii. Korpus: oba teksty, przycięte do `MAX_CHARS = 50 000` znaków (domyślny, szybki wariant szablonu).

**Zadanie 2b – słownik.** Posortowana lista znaków → `char_to_id`, `id_to_char`. Wyszło 49 znaków (w tym `\n` i `_` – podkreślenia oznaczające kursywę w Gutenbergu; w lab 6 je usuwałem, tu zostały – na obronie można to wskazać jako możliwą poprawkę).

**Zadanie 2c – pary do modelu językowego.** Okno 65 znaków przesuwane co 4: pierwsze 64 to `X`, ostatnie 64 (przesunięte o 1) to `y`. 7000 przykładów, podział **bez mieszania**: pierwsze 90% trening (6300), ostatnie 10% walidacja (700).

**Zadanie 2d – kodowanie pozycji.** `sinusoidal_positional_encoding(64, 48)` → tensor `[1, 64, 48]`; parzyste wymiary sinus, nieparzyste cosinus. Klasa `TokenAndPositionEmbedding` = `nn.Embedding` + pozycje. Wykres fal i heatmapa.

**Funkcje pomocnicze.** `plot_history` (loss i accuracy), `perplexity`, `count_parameters`, **baseline częstości znaków** (model, który zawsze podaje rozkład znaków z treningu – bez kontekstu).

**Zadanie 3 – Transformer.** `TransformerDecoderBlock` (`nn.MultiheadAttention` z `attn_mask`, residual + LayerNorm, FFN z GELU, dropout 0,1), `DecoderOnlyTransformer` = embedding z pozycjami + 2 bloki + `Linear(49)`. Trening: AdamW, lr 0,001, 5 epok, przycinanie gradientu do normy 1, loss = cross-entropy liczony **na każdym znaku** sekwencji.

**Zadanie 4a – generowanie.** `sample_from_logits` (temperatura + top-k), `generate_text` – 300 znaków, start od końcówki przykładu walidacyjnego, trzy ustawienia: (0,45, 5), (0,65, 10), (0,85, 20).

**Zadanie 4b – inspekcja attention.** Model zwraca mapy attention (`[batch, głowy, 64, 64]`); heatmapa ostatniego bloku, głowa 0; suma wag nad przekątną we wszystkich blokach i głowach.

---

## C. Wyniki (z notatnika)

| | val loss | perplexity | val accuracy |
|---|---|---|---|
| Baseline częstości znaków | 3,103 | 22,3 | – |
| Transformer, epoka 1 | 2,727 | 15,3 | 0,253 |
| Transformer, epoka 5 | **2,285** | **9,83** | **0,330** |

- Model ma **48 881 parametrów** (2 bloki, 4 głowy, wymiar 48).
- Loss treningowy (2,318) i walidacyjny (2,285) prawie równe i oba jeszcze spadają → model **niedouczony**, nie przeuczony. Więcej epok i danych (wariant GPU z szablonu) dałoby lepszy wynik.
- **Porównanie z lab 6 (ostrożnie!)**: GRU miał perplexity 5,3, tu 9,8. To nie znaczy, że Transformer jest gorszy: tu jest 7000 przykładów zamiast 30 000, 5 epok zamiast 8, okno 64 zamiast 80, inny korpus i słownik. Uczciwe porównanie wymagałoby tych samych ustawień.
- **Generowanie**: model nauczył się spacji, częstych krótkich słów („the”, „and”, „to”, „he”) i fragmentów imion („winni…”, „pooo…”), ale nie słów dłuższych – przy 5 epokach na 50 tys. znaków to oczekiwane. Niska temperatura = powtarzanie „the the”, wysoka = więcej zmyślonych słów.
- **Maska działa**: suma wag na przyszłych pozycjach = 0,000000 (heatmapa – trójkąt pod przekątną).

---

## D. Pytania, które mogą paść

1. **Co to Q, K, V?** Zapytanie, klucz, wartość – trzy projekcje tego samego wejścia. Q·K mówi, kto do kogo pasuje; softmax robi z tego wagi; wagi mieszają V.
2. **Po co dzielenie przez √d?** Żeby iloczyny nie rosły z wymiarem i softmax nie dawał prawie jedynek i zer (zanikający gradient).
3. **Po co maska kauzalna?** Bo model przewiduje następny znak – bez maski podejrzałby odpowiedź i nic by się nie nauczył; przy generowaniu przyszłości i tak nie ma.
4. **Jak sprawdziłeś, że maska działa?** Suma wag nad przekątną = 0 we wszystkich blokach i głowach; heatmapa ma zera nad przekątną.
5. **Po co kodowanie pozycji?** Attention nie zna kolejności; pozycje dodają informację „który to znak w sekwencji”.
6. **Dlaczego sinus i cosinus?** Różne częstotliwości dają każdej pozycji unikalny odcisk, wartości są ograniczone (−1…1) i nie trzeba ich uczyć; względne przesunięcia mają prostą postać.
7. **Po co kilka głów?** Każda może uczyć się innego rodzaju zależności (poprzedni znak, początek słowa, interpunkcja).
8. **Po co residual i LayerNorm?** Residual – skrót dla gradientu, warstwa uczy się poprawki; LayerNorm – stabilna skala aktywacji, szybszy i stabilniejszy trening.
9. **Co robi FFN w bloku?** Przetwarza informację zebraną przez attention, osobno dla każdej pozycji (attention miesza między pozycjami, FFN – wewnątrz pozycji).
10. **Czym jest decoder-only?** Stos bloków z maską kauzalną, generujący tekst znak po znaku – jak GPT. Bez osobnego encodera.
11. **Dlaczego X i y mają ten sam kształt?** Bo uczymy przewidywania następnego znaku na każdej pozycji naraz – jedna sekwencja daje 64 przykłady uczące.
12. **Co znaczy perplexity 9,8?** Model jest średnio tak niepewny, jakby wybierał spośród ok. 10 znaków (baseline – 22).
13. **Czy model jest przeuczony?** Nie – train i val loss prawie równe, oba spadają. Jest niedouczony.
14. **Dlaczego wygenerowany tekst jest słaby?** Mały model, 50 tys. znaków, 5 epok; nauczył się lokalnej struktury (spacje, krótkie słowa), nie sensu.
15. **Temperatura i top-k?** Temperatura zmienia „ostrość” rozkładu przed losowaniem; top-k zostawia k najlepszych kandydatów. Niżej – bezpieczniej i powtarzalnie, wyżej – różnorodnie, ale z błędami.
16. **Transformer vs RNN/GRU z lab 6?** Transformer patrzy na wszystkie wcześniejsze znaki naraz (równolegle, bez zanikania informacji), RNN niesie jeden stan krok po kroku. Liczby z lab 6 i 7 nie są wprost porównywalne (inne dane i ustawienia).
17. **Ile kosztuje attention?** Kwadratowo względem długości sekwencji (macierz 64×64 na głowę) – dlatego okno kontekstu jest ograniczone.
18. **Co byś poprawił?** Wariant GPU z szablonu (więcej danych, epok, większy wymiar), usunięcie `_` z tekstu, tokenizacja podsłów (temat lab 12).
