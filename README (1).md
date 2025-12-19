# 2D LiDAR SLAM Demo (Correlative Scan Matching + Log-Odds Occupancy)

Acest proiect este un demo 2D care simulează:
- o lume discretă (grid) cu obstacole desenate manual,
- un robot care se deplasează pe baza unui plan (A*),
- un senzor LiDAR (ray casting),
- un pipeline SLAM simplificat: predicție odometrică + corecție prin correlative scan matching + mapare occupancy (log-odds).

Interfața afișează două panouri:
- **Stânga:** Ground Truth (lumea reală, cu coliziuni “perfecte”)
- **Dreapta:** Harta SLAM (occupancy grid estimată) + traiectoria estimată (verde)

---

## Cerințe

- Python 3.9+ (recomandat)
- Dependențe:
  - `pygame`
  - `numpy`

Instalare:
```bash
pip install pygame numpy
```

---

## Rulare

Salvează scriptul ca, de exemplu, `slam_demo.py` și rulează:
```bash
python slam_demo.py
```

---

## Controale

### Mouse (doar în modul EDIT)
- **Click stânga**:
  1. setează START (prima celulă),
  2. setează GOAL/END (a doua celulă),
  3. apoi desenează pereți (obstacole).
- **Click dreapta**: șterge celula (inclusiv start/end dacă dai click pe ele).

### Taste
- **S**: pornește/oprește SLAM (doar dacă există START și END)
- **R**: reset harta SLAM (păstrează lumea desenată)
- **C**: clear total (lume + start/end + SLAM)
- **SPACE**: calculează și afișează traseu A* pe ground-truth (debug, doar ca referință vizuală)

---

## Pipeline (pe scurt)

La fiecare frame (când rulează):
1. **Planificare** pe harta estimată (variantă de planificare cu “inflation”):
   - rulează A* spre goal; dacă nu există rută, alege o frontieră (celulă unknown lângă liber).
2. **Control** spre waypoint (un controller simplu).
3. **Mișcare robot real** cu coliziune pe ground-truth.
4. **Scanare LiDAR** din poziția reală.
5. **Predicție SLAM** din odometrie (cu zgomot).
6. **Scan matching (correlative, coarse-to-fine)** pentru corecția poziției estimate.
7. **Update hartă** occupancy prin log-odds (free pe raze, occupied pe hit endpoint).

---

## Parametri importanți (tuning)

### Pentru “găuri” în pereți / ratări de celule ocupate
- `OCC_THR` (prag ocupat) — dacă e prea mare, ai nevoie de mai multe hit-uri ca să marchezi “occupied”.
  - Valoare curentă: `OCC_THR = 0.70` (intenționat mai mic, pentru a închide pereți subțiri).
- `L_OCC` (cât adaugi pe hit) — dacă e prea mic, pereții se “închid” greu.
  - Valoare curentă: `L_OCC = 0.95`.

### Pentru planificare sigură (fără “tăieri” prin UNKNOWN)
- `UNKNOWN_COST` — costul celulelor necunoscute în A*.
  - Valoare curentă: `UNKNOWN_COST = 8.0` (descurajează puternic traversarea prin unknown).

### Pentru protecție la “carving” al pereților
- În update-ul de free-cells există un buffer de 1 celulă înainte de endpoint la hit:
  - reduce șansa ca zgomotul de distanță să marcheze pereți ca liberi.

### Safety buffer (inflation) în planificare
- `SOFT_OCC_THR` — prag mai mic folosit doar la planificare (celule “probabil ocupate” devin obstacole).
- `INFLATE_RAD` — umflă obstacolele cu 1 celulă (8-neighborhood).
  - Ajută masiv când ai o singură celulă “ratată” care altfel ar crea o “portiță” falsă în perete.

---

## De ce pot diferi traiectoriile Ground Truth vs SLAM

Este normal ca traiectoria estimată (verde) să difere de cea reală (albastru), deoarece:
- robotul real are coliziune “perfectă” pe ground-truth,
- robotul estimat se mișcă prin integrarea odometriei și e corectat periodic prin scan matching,
- dacă harta SLAM ratează o celulă ocupată critică, planner-ul poate încerca să treacă prin ea, iar robotul real se blochează -> divergență.

Fixurile cheie pentru a reduce acest efect sunt deja incluse:
- prag OCC mai mic + hit mai puternic,
- UNKNOWN_COST mare,
- planning map separat cu “soft obstacles” + inflation.

---

## Limitări cunoscute

- Nu există loop closure. În scenarii lungi, drift-ul se acumulează.
- Scan matching este discret și poate deveni ambigu în coridoare lungi / geometrii repetititve.
- Maparea este simplificată (grid + log-odds) și poate necesita tuning în funcție de harta desenată.

---
