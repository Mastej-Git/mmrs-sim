# Przebudowa warstwy sterowania na sieci Petriego — podsumowanie (fazy 0–8)

Punkt wyjścia: tag `fixed-thesis-state-bfgc` (5cbcc9d, stan z pracy magisterskiej).
Stan końcowy: commit 97c00dc (gałąź `73-repo-clean-up`).

## 1. Stan przed przebudową

- **Alokacja zasobów:** klasa RAM z listami priorytetów zasobów. Robot generował zdarzenia
  `EVENT_GET_ACCESS` / `EVENT_BRAKE` w punktach `t_query` / `t_critical` każdej krzywej.
  Do tego dochodziła ręczna logika zwalniania sektorów i sektory prywatne.
- **Unikanie zakleszczeń:**
  - test bezpieczeństwa `is_state_safe` (wariant algorytmu bankiera na zbiorach R/PH);
  - awaryjne rozwiązywanie zakleszczeń `_break_priority_deadlock`, które mogło wydać
    niebezpieczny przydział.
- **Rekonfiguracja tras:**
  - offline (`OfflinePathReconfigurator`, `OfflinePathReconfigurationAlg1`);
  - online jako objazd z dwóch krzywych sześciennych (`DynamicPathReconfigurator`) z wirtualnym
    sprawdzaniem kolizji;
  - objazdy offline miały załamania styczności 44–72°.
- **Metody sterowania:** `DEFAULT`, `ONLY_OFFLINE`, `ONLY_ONLINE`, `OFFLINE_DYNAMIC`, `NO_COLLISION`.
- **Zidentyfikowane problemy:**
  - wycieki zasobów (robot kończył trasę, trzymając zasoby);
  - wspólny identyfikator zasobu dla wszystkich konfliktów jednej pary krzywych, co prowadziło
    do livelocku;
  - kolizje fizyczne w trybach z rekonfiguracją;
  - brak testów i brak powtarzalnego porównania wyników.

## 2. Fazy

| Faza | Commit | Zmiana |
|------|--------|--------|
| 0 | f2c5a29 | `benchmark.py`: deterministyczny przebieg bez GUI (wszystkie scenariusze × metody), metryki, `--compare`, `baseline.json` ze starego kodu |
| 1 | 58aa110 | Usunięta rekonfiguracja offline (tryby `ONLY_OFFLINE`, `OFFLINE_DYNAMIC`) |
| 2 | 54c05d5 | Zasób = jeden klaster konfliktu (indeks klastra w id), zapamiętane oryginalne sektory przed scaleniem, globalna współrzędna łukowa `s` (`PathCoordinate`), zwalnianie według `s`; pierwsze testy |
| 3 | 4127190 | Rdzeń sieci Petriego w czystym Pythonie (`control/petri_nets/`: miejsca, przejścia, oznakowania, graf osiągalności, P-niezmienniki); usunięte analityczne metody rozszerzania sektorów i ich zakładka |
| 4 | 9b4160b | `MMRSNet`: sieć S³PR-like budowana z sektorów, ocena wykonalności (`feasible` / `infeasible` / `invalid`); scenariusze poprawione tak, by trasy zaczynały się i kończyły w sektorach prywatnych |
| 5 | 7185e51 | `NetSupervisor`: przydział FCFS + test bankiera na oznakowaniu, dozwolony horyzont `horizon_s` przekazywany do profilu prędkości |
| 6 | d899cb5 | Stopniowe zwalnianie: każdy zasób zwracany po minięciu ostatniego oryginalnego sektora, który go używa (`gradual_release`) |
| 6b | c78c907 | Zajmowanie grupami stykających się oryginalnych sektorów (`group_acquisition`) i krata etapów robota (a, r), w której zwolnienie może nastąpić przy oczekującym żądaniu |
| 7 | 55972e6 | `RouteBypass`: objazd jako transakcja na sieci (przebudowa układu i sieci, mapowanie stanu, test, zatwierdzenie albo wycofanie) |
| 8 | b200053, 97c00dc | Usunięty martwy kod (RAM, Resource, R/PH-zdarzenia, stary objazd), panel debug pokazujący oznakowanie sieci, UML, README, usunięte `cvxpy` i zduplikowany scenariusz |

## 3. Nowa architektura

```
ścieżki Bézier ─▶ sektory kolizji ─▶ scalanie ─▶ MMRSNet ─▶ NetSupervisor ─▶ horizon_s ─▶ StagePassControl ─▶ RobotMotionControl
                                                    ▲              │
                                                    └─ RouteBypass ◀┘ (tylko DYNAMIC)
```

- **Model.**
  - Jedno miejsce o pojemności 1 na zasób.
  - Na robota krata miejsc etapów `agv{i}_a{a}r{r}` (a akwizycji, r zwolnień).
  - Akwizycje są sterowalne: żądane z wyprzedzeniem drogi hamowania przed wjazdem do grupy.
  - Zwolnienia są niesterowalne: odpalane, gdy robot minie koniec sektora.
  - P-niezmienniki: zasób + etapy, które go trzymają = 1; każdy robot ma jeden token etapu.
- **Nadzór.**
  - W każdym cyklu: zwolnienia, kolejka żądań FCFS, przydział tylko wtedy, gdy przejście jest
    aktywne i oznakowanie po odpaleniu jest bezpieczne (istnieje kolejność, w której roboty
    dojeżdżają do końca jeden po drugim).
  - Robot jedzie najdalej do wjazdu do następnej nieprzydzielonej grupy.
- **Brak hold-and-wait.** W poprawnych scenariuszach czekający robot nie trzyma żadnego zasobu.
  Dlatego test bankiera nie odrzucił ani jednego żądania we wszystkich przebiegach.
- **Warunek poprawności.** Trasy zaczynają się i kończą w sektorach prywatnych. Scenariusze, które go
  łamią, dostają werdykt `invalid` i nie są symulowane.
- **Objazd (DYNAMIC).** Trigger, kryterium kosztu i geometria:
  - Próbowany, gdy żądanie robota bez zasobów zostało odrzucone, a przewidywane oczekiwanie
    przekracza dodatkowy czas objazdu.
  - Geometria: kwadratowy B-spline przesunięty o 1× / 2× zasięgu konfliktu, na obie strony,
    skręt ≤ 75°.
  - Zatwierdzenie tylko wtedy, gdy:
    - żaden zasób nie jest trzymany podwójnie;
    - żadne nadane pozwolenie nie zostaje odebrane;
    - oznakowanie jest bezpieczne;
    - robot może jechać objazdem.

  W przeciwnym razie nic się nie zmienia.
- **Metody sterowania:** `DEFAULT` (sieć), `DYNAMIC` (sieć + objazdy), `NO_COLLISION` (brak
  koordynacji, dolna granica czasu).

## 4. Wyniki (benchmark, 28 scenariuszy, dt = 0.05 s)

| | stary DEFAULT | stary ONLY_ONLINE | nowy DEFAULT | nowy DYNAMIC |
|---|---|---|---|---|
| Ukończone przebiegi | 27 | 26 (1 stall, 1 timeout) | 27 | 27 |
| Kolizje fizyczne (przebiegi) | 3 (2) | 6 (2) | **0** | **0** |
| Przebiegi z wyciekiem zasobów | 7 | 2 | **0** | **0** |
| Suma czasu oczekiwania [s] | 2303 | 3263 | 530 | 518 |
| Odrzucenia przez test bankiera | – | – | 0 | 0 |

Jedyny nieukończony przebieg w nowej wersji to `two_parabolas_uerror_2` (werdykt `invalid`).
Stary kod go uruchamiał i dochodziło w nim do 2 kolizji.

| Porównanie (scenariusze ukończone w obu) | Makespan | Flowtime | Lepiej / gorzej |
|---|---|---|---|
| stary DEFAULT → nowy DEFAULT (26) | −39.7% | −19.1% | 22 / 0 |
| stary ONLY_ONLINE → nowy DYNAMIC (25) | −13.9% | −8.4% | 20 / 1¹ |
| nowy DEFAULT → nowy DYNAMIC (27) | −1.1% | −0.2% | 2 / 0 |
| całe bloki → grupy + stopniowe zwalnianie (27) | −12.4% | −8.3% | 18 / 0 |
| NO_COLLISION → nowy DEFAULT (27), koszt koordynacji | +18.3% | +7.5% | – |

¹ `thesis_experiment_5`: 50.65 s → 54.70 s. Stary tryb wykonał tam 7 objazdów.

Statystyki objazdów (DYNAMIC, wszystkie scenariusze):
- 63 próby, 4 zatwierdzone objazdy w 3 scenariuszach:
  - `six_circles`: makespan 35.25 → 28.15 s;
  - `three_circles`: makespan 35.25 → 29.05 s;
  - `twisted_path_1`: flowtime 150.95 → 143.90 s.
- Odrzucone kandydatury: geometria 134, koszt 55, blokada 38, odebranie pozwolenia 14,
  punkt końcowy w sektorze 2.
- 29 razy oczekiwanie było zbyt krótkie, by w ogóle próbować objazdu.

## 5. Zmiany w kodzie i interfejsie

- **Nowe moduły:**
  - `control/MMRSNet.py`, `control/NetSupervisor.py`, `control/RouteBypass.py`, `control/PathCoordinate.py`;
  - `control/petri_nets/`;
  - `benchmark.py`;
  - `tests/` (7 plików, 101 testów, wcześniej 0).
- **Usunięte:**
  - `Resource.py`, `DynamicPathReconfigurator.py`, `OfflinePathReconfigurator.py`,
    `OfflinePathReconfigurationAlg1.py`;
  - klasa RAM;
  - zakładka `SectorBoundaryTab`;
  - pola `Sector.t_query` / `t_critical`, metody zdarzeń w `RobotState` i pola `bypass_*` w `AGV`.
- **`AGV.horizon_s`:** jedyny sygnał od nadzorcy do warstwy ruchu (domyślnie ∞).
  `RobotState.R` / `PH` są tylko odbiciem oznakowania sieci.
- **Flagi:** `StageTransitionControl.gradual_release` i `group_acquisition` (benchmark:
  `--block-release`, `--block-acquisition`).
- **Panel debug** pokazuje werdykt, rozmiar sieci, wolne zasoby, kolejkę żądań, P-niezmienniki, a dla
  każdego robota miejsce etapu, zasoby i horyzont.
- **Zależności:** uv zamiast Poetry, Python ≥ 3.13, bez `cvxpy`.

## 6. Ograniczenia i otwarte kwestie

- **Ruch jest kinematyczny wzdłuż ścieżki.** Pozycja robota leży dokładnie na krzywej, więc zero kolizji
  wynika z geometrii. Przy rzeczywistym modelu (2,0) poprawność zależy od dwóch warunków:
  - błąd boczny musi mieścić się w zapasie `0.1·(r_i + r_j)`;
  - robot nie może przekroczyć `horizon_s`.
- **Ostre fragmenty ścieżek.** Krzywizna dochodzi do 56 1/m, a na złączach skacze. W `twisted_path_1`
  styczna obraca się o 173°. Profil prędkości nie uwzględnia krzywizny.
- **Moment budowy sieci.** Sieć powstaje przy wczytaniu scenariusza, więc metodę sterowania trzeba wybrać
  przed wczytaniem.
- **Zakres objazdów.** Objazd zastępuje fragment trasy; prawdziwy wybór między alternatywnymi trasami w sieci
  nie jest zaimplementowany.
