# Plan nauki: SNiDL lab 6 i lab 7 (tryb głosowy)

Cel: obronić notatniki 6 (modele sekwencyjne i attention) i 7 (Transformery) – oba są oddane, czekają na ocenę.
Format: rozmowa głosowa. W każdej sesji: (1) Claude tłumaczy pojęcie prostymi słowami i porównaniem, (2) łączy je z zadaniem w notatniku i z moimi liczbami, (3) zadaje 3–4 pytania kontrolne, ja odpowiadam własnymi słowami, Claude poprawia.
Szczegóły i odpowiedzi: `lab6/NAUKA.md`, `lab7/NAUKA.md`. Wykresy warto mieć otwarte w notatnikach na ekranie obok.

Łącznie 6 sesji po ok. 20–25 minut. Sesje 1–3 to lab 6, 4–6 to lab 7. Na końcu próbna obrona.

---

## Sesja 1 – Model językowy na znakach (lab 6, zadanie 1)
| Pojęcie | Co to jest, w jednym zdaniu | Gdzie w notatniku | Moje liczby |
|---|---|---|---|
| Znakowy model językowy | Model dostaje 80 znaków i zgaduje 81. – to klasyfikacja na tyle klas, ile jest znaków | zad. 1c | 53 znaki w słowniku, 30 000 przykładów |
| Słownik i kodowanie | Każdy znak dostaje numer, tekst staje się ciągiem liczb | zad. 1b | `char_to_id`, `id_to_char` |
| Okno przesuwne | Okno 80 znaków przesuwane co 3; cel = znak tuż po oknie | zad. 1c | train 27 000, walidacja 2 973 |
| Podział bez mieszania + przerwa | Walidacja to końcówka książki; przerwa 27 przykładów, bo okna na siebie zachodzą | zad. 1c | przerwa 27 |
| Baseline częstości | Model „bez kontekstu”, zawsze podaje rozkład znaków | funkcje pomocnicze | perplexity 19,8, accuracy 0,19 (zawsze spacja) |
| Perplexity | „Spośród ilu znaków model średnio zgaduje” = e^loss | funkcje pomocnicze | – |

Pytania kontrolne: Dlaczego nie mieszamy przykładów przed podziałem? Co znaczy perplexity 19,8? Dlaczego baseline zawsze zgaduje spację?

## Sesja 2 – RNN, LSTM, GRU (lab 6, zadania 2–3a)
| Pojęcie | Co to jest | Gdzie | Liczby |
|---|---|---|---|
| Embedding | Tabela wektorów – numer znaku wybiera wiersz, wektory się uczą | `RecurrentLM` | 53 × 48 |
| RNN i stan ukryty | Czyta znak po znaku, niesie „notatkę” o przeczytanym (96 liczb) | zad. 2 | perplexity 5,93, acc 0,509 |
| Zanikający gradient | Przy długich sekwencjach sygnał błędu słabnie przez wiele mnożeń – RNN zapomina dalekie znaki | zad. 2 (komentarz) | – |
| Bramki LSTM | Komórka pamięci + 3 bramki: co zapomnieć, co dopisać, co wypuścić | zad. 3a | 63 749 parametrów, ppl 5,74 |
| Bramki GRU | Prostsza wersja: 2 bramki, bez osobnej komórki | zad. 3a | 49 733 parametrów, **ppl 5,31 – najlepszy** |
| Loss vs accuracy | Loss ocenia cały rozkład, accuracy tylko top-1 – mogą się nie zgadzać | zad. 3a | LSTM: niższy loss niż RNN, ale niższe accuracy |
| Niedouczenie vs przeuczenie | train ≈ val i oba spadają → niedouczony | zad. 2–3 | – |

Pytania: Czym LSTM różni się od RNN? Dlaczego GRU ma mniej parametrów niż LSTM? Dlaczego LSTM ma niższy loss, ale niższe accuracy niż RNN?

## Sesja 3 – Generowanie i attention pooling (lab 6, zadania 3b–4)
| Pojęcie | Co to jest | Gdzie | Liczby |
|---|---|---|---|
| Autoregresja | Model przewiduje znak, dokleja go i przewiduje następny | zad. 3b | – |
| Temperatura | Wyostrza (niska) albo spłaszcza (wysoka) rozkład przed losowaniem | zad. 3b | 0,45 / 0,7 / 0,9 |
| Top-k | Losowanie tylko spośród k najlepszych znaków | zad. 3b | 5 / 10 / 20 |
| Porównanie z losowym generatorem | Pokazuje, że model nauczył się składni (spacje, słowa), nie sensu | zad. 3b | „said pooh”, „piglet” vs „pesn wop” |
| Attention pooling | Model daje każdej pozycji wagę i bierze ważoną sumę stanów zamiast tylko ostatniego | zad. 4a | GRU+attention ppl 11,7 – gorzej |
| Dlaczego gorzej | Na starcie wagi są równe (1/80) – ostatnie znaki rozmyte w średniej, model długo uczy się, gdzie patrzeć | zad. 4a (komentarz) | 6 epok na poziomie baseline'u |
| Wariant attention + ostatni stan | Kontekst z attention sklejony z ostatnim stanem | zad. 4a | ppl 5,27 ≈ GRU |
| Interpretacja wag | Model patrzy prawie wyłącznie na ostatnie znaki | zad. 4b | ostatnie 10 pozycji: 99% wagi |

Pytania: Co daje niska, a co wysoka temperatura? Dlaczego czysty attention pooling uczył się tak wolno? Na co patrzy model według wag attention i czy to ma sens?

## Sesja 4 – Mechanizm attention od środka (lab 7, zadanie 1)
| Pojęcie | Co to jest | Gdzie | Liczby |
|---|---|---|---|
| Self-attention | Każdy znak zbiera informację od innych, w proporcji do tego, jak bardzo do siebie pasują | zad. 1 | 4 tokeny × 4 liczby |
| Q, K, V | Zapytanie „czego szukam”, klucz „co oferuję”, wartość „co przekażę” | zad. 1 | kształty 4×4 |
| Skalowanie √d | Żeby softmax nie był skrajny przy dużych wymiarach | zad. 1 | – |
| Softmax po wierszu | Zamienia wyniki na wagi 0–1 sumujące się do 1 | zad. 1 | sumy wierszy = 1 |
| Maska kauzalna | Zera nad przekątną – nie widać przyszłości | zad. 1 + 4b | waga przyszłości = 0,0 |

Pytania: Wyjaśnij Q, K, V na przykładzie. Po co √d? Co pokazuje heatmapa z maską i dlaczego pierwszy wiersz ma jedną jedynkę?

## Sesja 5 – Budowa Transformera (lab 7, zadania 2–3)
| Pojęcie | Co to jest | Gdzie | Liczby |
|---|---|---|---|
| Uczenie na każdej pozycji | X i y to ta sama sekwencja przesunięta o 1 – jedno okno daje 64 przykłady | zad. 2c | X i y: 7000 × 64 |
| Kodowanie pozycji | Odcisk pozycji z fal sin/cos dodany do embeddingu, bo attention nie zna kolejności | zad. 2d | [1, 64, 48] |
| Multi-head | 4 równoległe attention, każde może patrzeć na coś innego | zad. 3 | 4 głowy |
| Residual + LayerNorm | Skrót dla gradientu + stabilna skala | zad. 3 | – |
| FFN | Mała sieć na każdej pozycji, przetwarza to, co zebrał attention | zad. 3 | 48 → 128 → 48 |
| Decoder-only | Stos bloków z maską, jak GPT | zad. 3 | 2 bloki, 48 881 parametrów |
| Wynik | Wyraźnie lepiej niż baseline, niedouczony | zad. 3 | ppl 9,83 vs 22,3 |

Pytania: Dlaczego bez kodowania pozycji model byłby „ślepy na kolejność”? Co robi residual? Czym różni się praca attention od pracy FFN?

## Sesja 6 – Generowanie, porównanie lab 6 vs lab 7, próbna obrona
| Pojęcie | Co to jest | Gdzie | Liczby |
|---|---|---|---|
| Generowanie Transformerem | To samo co w lab 6, ale model patrzy na 64 ostatnie znaki naraz | zad. 4a | 3 ustawienia temperatury/top-k |
| Inspekcja attention | Heatmapa jednej głowy – trójkąt pod przekątną | zad. 4b | suma nad przekątną 0,000000 |
| Transformer vs RNN | Równoległe, bezpośrednie patrzenie na cały kontekst vs jedna notatka niesiona krok po kroku | lab 6 + 7 | GRU ppl 5,3 vs Transformer 9,8 – inne ustawienia, nie porównywać wprost |
| Koszt attention | Rośnie z kwadratem długości sekwencji | – | 64 × 64 na głowę |

Próbna obrona: Claude zadaje po kolei 10 losowych pytań z `lab6/NAUKA.md` (część D) i `lab7/NAUKA.md` (część D), bez podpowiedzi; ja odpowiadam, potem dostaję ocenę i listę tematów do powtórki.

---

### Jak zacząć rozmowę głosową
Na początku każdej sesji powiedz: „Sesja N z planu nauki lab 6/7” i otwórz odpowiedni notatnik z wykresami. Claude prowadzi według tabeli: najpierw tłumaczy pojęcie porównaniem z życia, potem pokazuje, gdzie jest w kodzie, potem pyta.
