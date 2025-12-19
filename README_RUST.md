# 2D LiDAR SLAM & Autonomous Navigation (Rust Version)
Acest proiect este o simulare avansată de robotică dezvoltată în Rust, care implementează un pipeline complet de SLAM (Simultaneous Localization and Mapping) și Pathfinding (A*). Aplicația permite unui robot să exploreze un mediu necunoscut, să își construiască propria hartă de ocupare și să navigheze autonom către o destinație.

## Structura Proiectului
Proiectul este organizat modular pentru a separa simularea fizică de logica de navigare:

- `main.rs`: Nucleul aplicației. Conține interfața grafică, algoritmul de planificare A* și sistemul SLAM (Scan Matching & Occupancy Grid).

- `lidar_driver.rs`: Simulează senzorul LiDAR. Calculează razele de scanare și detectează distanța până la obstacolele din jur.

- `hardware.rs`: Conține funcții matematice de bază (ex: algoritmul Bresenham) pentru calculul celulelor parcurse de razele senzorului.

- `Cargo.toml`: Fișierul de configurare care gestionează dependențele proiectului (biblioteca macroquad).
## Cerințe Sistem
- **Limbaj**: Rust (Cargo) instalat.

- **Dependențe**: macroquad (pentru grafică) și std (pentru algoritmi).

## Rulare program
### **Pregătire:** Asigură-te că fișierul Cargo.toml conține:


**[dependencies]**
- `macroquad = "0.4"` 

**Compilare și Rulare**: Deschide terminalul în folderul proiectului și execută:

Bash
`cargo run`

**Notă**: Prima rulare va dura mai mult pentru a descărca și compila biblioteca macroquad.

 ## Controale și Utilizare
Interfața este împărțită în două panouri: Real World (lumea reală, definită de tine) și Harta SLAM (ceea ce „vede” robotul).

- Etapa de Editare (Modul EDIT)

- **Click Stânga (1)**: Setează punctul de START (Portocaliu).

- **Click Stânga (2)**: Setează punctul de DESTINAȚIE (Turcoaz).

- **Click Stânga (continuu)**: Desenează pereți/obstacole (Negru).

- **Click Dreapta**: Șterge pereți, start sau goal.

### Etapa de Simulare (Taste)

- **Tasta [S]**: Pornește/Oprește simularea SLAM (Robotul începe să se miște autonom).

- **Tasta [R]**: Resetează harta SLAM (Dreapta), dar păstrează labirintul desenat.

- **Tasta [C]**: Șterge tot (Clear) pentru a începe o configurație nouă.

- **Tasta [SPACE]**: Calculează și afișează traseul A* ideal pe harta reală (pentru debug).

## Caracteristici Tehnice
### 1. Navigație și Planificare

- **Algoritm A***: Calculează drumul optim spre destinație pe harta explorată.

- **Inflation Path**: Obstacolele sunt „umflate” virtual pentru a asigura o distanță de siguranță între robot și perete.

- **Frontier Exploration** : Dacă drumul spre destinație este complet blocat, robotul caută zone necunoscute (frontiere) pentru a continua explorarea.

### 2. Pipeline-ul SLAM

- **LiDAR Simulation** : Folosește 180 de raze cu o rază de acțiune de 16 unități pentru a detecta pereții.

- **Log-Odds Mapping** : Actualizează probabilitatea fiecărei celule de a fi ocupată. Zonele prin care trec razele devin "libere" (alb), iar punctele de impact devin "ocupate" (negru).

- **Correlative Scan Matching**: Corectează eroarea de mișcare (odometrie) prin compararea scanării curente cu harta deja existentă, asigurând o aliniere precisă.