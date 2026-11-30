# Resmi Profesyonel 101 Okey — Oyun Motoru, Tam El Çözücü, Yapay Zekâ ve Matematiksel Strateji El Kitabı

Python ile sıfırdan geliştirilmiş; **Resmi Profesyonel 101 Okey** kurallarını (**Tekli / Takımlı (Eşli)**, **Düz / Katlamalı** ve **`150+` Açılış Bonusu (`-202`)** ile) eksiksiz uygulayan; milisaniye düzeyinde çalışan tam el çözücülü (*Branch & Bound*), bilgi-kümesi tabanlı yapay zekâ ajanlarına (`PlannerAgent`, `IS-MCTS`, `Neural IS-MCTS`, `Heuristic`) ve yerel bir web arayüzüne sahip açık kaynaklı oyun motoru ve matematiksel strateji araştırma projesi.

---

## 1. Proje Mimarisi

```text
101 okey/
├── tiles.py                   # 106 taşlık deste, Gösterge/Okey/Sahte Okey, per/seri/çift doğrulama
├── solver.py                  # Tam Branch & Bound el çözücü (Seri >=101, Çift >=5, min deadwood)
├── engine.py                  # 4 oyunculu headless oyun motoru (Tekli/Eşli, Düz/Katlamalı, 150+ = -202)
├── benchmark.py               # Koltuk rotasyonlu çoklu ajan turnuva kıyaslayıcısı
├── analyze_strategy.py        # 4 modda karar telemetrisi, 150-chase & Counterfactual Okey EV analizi
├── agents/
│   ├── base.py                # Ortak Agent arayüzü (yalnızca Observation görür, hile yapamaz)
│   ├── heuristic_agent.py     # Güçlü kural tabanlı taban ajan + taş sayma savunması
│   ├── ismcts_agent.py        # PUCT + Top-K budamalı Single-Observer IS-MCTS
│   ├── neural_ismcts_agent.py # PyTorch PolicyValueNet güdümlü sıfır-rollout IS-MCTS
│   └── planner_agent.py       # CRN (Common Random Numbers) tabanlı PlannerAgent v1 & v2
├── ml/
│   ├── encoding.py            # 402 boyutlu durum tensörü (Tekli/Eşli + Katlamalı) & 61 boyutlu aksiyon uzayı
│   ├── model.py               # LayerNorm + GELU ResMLP PolicyValueNet
│   └── train_supervised.py    # CUDA destekli 4-modlu supervised warm-start eğitim boru hattı
├── web/
│   ├── server.py              # FastAPI backend (Oyna & Seyret, Eşli/Katlamalı modları)
│   └── static/index.html      # Sıfır-build-step koyu zümrüt çuha temalı Web UI
└── tests/
    ├── test_rules.py          # Resmi kurallar, 12-13-1 yasağı, 150+ (-202), Eşli baraj & el silme
    ├── test_agents.py         # Ajan yasallığı, determinizasyon, hız ve bilgi-gizliliği testleri
    └── test_ml.py             # Tensör boyutları, aksiyon maskeleme ve Neural IS-MCTS testleri
```

---

## 2. Oyun Kuralları & Motor (`engine.py` & `solver.py`) Nasıl Çalışır?

### Taşlar, Gösterge ve Sahte Okey (`tiles.py`)
- **106 Taş:** 4 renk (`RED`, `YELLOW`, `BLUE`, `BLACK`), `1–13` arası ikişer kopya (104 taş) + **2 Sahte Okey**.
- **Gösterge ve Okey:** Ortadaki desteden açılan gösterge taşının aynı renginde `(numara % 13) + 1` numaralı taş **Okey** olur (`13 → 1` döner). **Sahte Okey**, joker değildir; yalnızca aktif Okey'in rengini ve numarasını birebir temsil eder.
- **Kesin Kurallar:** `12-13-1` sarmal serisi hem `build_run`, hem `validate_meld`, hem de `solver.py` içinde kesin olarak reddedilir.

### Tam El Çözücü (`solver.py`)
- Pivot-taş sıralı **Branch & Bound** algoritması kullanır; 6+ uzunluktaki serileri 3–5'lik alt serilere bölerek dallanmayı minimize eder.
- `solve_best_opening`: El açma için maksimum seri/per puanını bulur (`>= 101` veya Katlamalı barajı).
- `solve_best_pairs`: En fazla çift sayısını bulur; eldeki Okey'leri en yüksek tekil taşlarla eşleyerek deadwood cezasını azaltır.
- `solve_min_deadwood`: Açılmış ellerde kalan cezayı minimize eden perleri (kullanılmayan Okey'in `+101` cezasını hesaba katarak) çözer.
- **Performans:** 2 Okey içeren 22 taşlık ellerde dahi ortalama **1.61 ms** (maksimum **8.49 ms**).

### Tur Döngüsü, 150+ Bonusu ve Takımlı (Eşli) Kurallar (`engine.py`)
- **Dağıtım:** Başlayan oyuncuya 22, diğer 3 oyuncuya 21 taş; ortada 21 taşlık çekme destesi.
- **Yandan Taş Alma (`TAKE_DISCARD`):** Solundaki oyuncunun attığı taşı almak **yalnızca** o taş aynı tur içinde hemen açılışta, yeni perde veya işlek olarak kullanılabiliyorsa yasaldır (`must_use_tile_id` ile zorunlu kılınır).
- **`150+` Açılış Bonusu (`-202`):** Seri/per ile elini **`≥ 150` puanla** açan oyuncuya anında **`-202` puan bonus** yazılır.
- **Oyun İçi Cezalar:**
  - Masadaki açık perlere işlenebilen (**işlek**) bir taşı bitmeden atmak: **`+101`**
  - Bitmeden **Okey** atmak: **`+101`**
- **Takımlı (Eşli) Mod (`team_mode=True`):**
  - Karşılıklı oturanlar eş olur: **Takım 0 = `(P0, P2)`**, **Takım 1 = `(P1, P3)`**.
  - **Asimetrik Katlamalı Barajı:** Eşinin açtığı yüksek sayı seni yükseltmez — örneğin eşin `140` açtıysa sen hâlâ `101` ile açabilirsin; rakipler ise en az `141` açmak zorundadır. Aynı kural çift barajı için de geçerlidir.
  - **Eş El Silme (101 Okey Plus Standardı):** Bir oyuncu elini bitirdiğinde, **eşinin elinde kalan taşların cezası (açmamış olsa bile) silinir (`0` puan)**; yalnızca oyun içi ceza/bonusları (ör. `+101` işlek cezası veya `-202` 150+ bonusu) kalır.
- **El Sonu Puanlama (En Düşük Skor Kazanır):**
  - Normal bitme: **`-101`** | **Okeyle / Elden / Çiftle Bitme:** her biri **`×2`** çarpan (birikir; ör. Elden + Okey = **`-404`** ve rakiplere **`×4`**).
  - Açamayan rakip: Sabit **`+202`** × `win_multiplier`.
  - Seri açmış rakip: Kalan taşların toplamı (elde kalan Okey **`+101`**) × `win_multiplier`.
  - Çift açmış rakip: `(Kalan taşların toplamı × 2)` × `win_multiplier`.
  - Ortadaki deste biterse kazanan bonusu ve eş el silme uygulanmaz; herkes kendi el cezasını + oyun içi ceza/bonuslarını alır.

---

## 3. Yapay Zekâ Gelişim Süreci, CUDA Eğitimi & Benchmark Sonuçları

### Yeni Kurallar İçin `PolicyValueNet v2` CUDA Eğitimi
- **Durum Tensörü:** `STATE_DIM = 402` (7 taş düzlemi × 52 + 38 bağlam/kural/çözücü özelliği; `katlamali` ve `team_mode` bayrakları dahil), `ACTION_DIM = 61`.
- **Veri Seti:** Tüm 4 modda (Tekli Düz, Tekli Katlamalı, Takımlı Düz, Takımlı Katlamalı — hepsinde `150+ = -202` aktif) eşit dağıtılmış **2.400 oyun / 76.704 karar örneği** (69.034 eğitim / 7.670 doğrulama).
- **Eğitim Sonucu (NVIDIA RTX 4060 CUDA, 18 Epoch):** En iyi doğrulama kaybı **`val_loss = 1.0235`** (Epoch 4), zirve doğrulama politika doğruluğu **`%69.31`** (Epoch 6), doğrulama değer MSE **`0.0311`** (`checkpoints/pv_net_v2.pt`).

### Turnuva Benchmark Özeti
Tüm turnuvalar **koltuk rotasyonlu** ve yalnızca `Observation` kullanılarak koşulmuştur:

| Ajan / Mod | Ort. Skor (↓ iyi) | Kazanma % | Açma % | Karar Süresi |
|---|---:|---:|---:|---:|
| **Tekli Düz:** `PlannerAgent v2` (80 CRN) vs 3× `Heuristic` | **40.48** vs 61.51 | **%16.7** vs %8.9 | %78.3 vs %80.6 | 199.5 ms |
| **Tekli Katlamalı (`150+`):** `Neural-ISMCTS v2` (60 iter, `pv_net_v2.pt`) vs 3× `Heuristic` | 106.10 vs 90.60 | %2.5 vs %5.8 | %57.5 vs %61.7 | 527.5 ms |
| **Tekli Katlamalı (`150+`):** `PlannerAgent v2` (agresif `118+` 150-kovalama) vs 3× `Heuristic` | 111.78 vs 86.92 | %5.0 vs %10.8 | %55.0 vs %61.7 | 273.8 ms |

> [!IMPORTANT]
> **Benchmark'tan Çıkan Kritik Keşif (Katlamalıda 150+ Tuzağı):** `PlannerAgent v2`, Katlamalı masada `118–149` puan varken `150+` (`-202`) kovalamak için 1 tur beklediğinde açılış oranı `%61.7`'den `%55.0`'e düştü ve skoru kötüleşti (`111.78` vs `86.92`). Bunun sebebi Katlamalıda rakibin barajı yükseltip seni kilitleme riskidir. Bu bulgu sonrası `PlannerAgent`'ın kovalama eşiği **Düz 101 için `≥ 128` puan (yerde `≥ 10` taş)**, **Katlamalı için `≥ 138` puan (yerde `≥ 14` taş)** olarak kalibre edildi.

---

## 4. Ampirik 101 Okey Strateji Bulguları (4 Mod × 480 Oyuncu-El = 1.920 Oyuncu-El)

`PlannerAgent v2` ile 4 modun her birinde **120'şer el (480 oyuncu-el, toplam 1.920 oyuncu-el)** simüle edilerek karar anlarındaki CRN beklenen değer (EV) eğilimleri çıkarılmıştır:

| Karar / Metrik | Tekli Düz | Tekli Katlamalı | Takımlı (Eşli) Düz | Takımlı (Eşli) Katlamalı |
|---|---:|---:|---:|---:|
| **Ortalama Oyuncu Puanı (↓ iyi)** | `+54.44` | `+89.27` | **`+40.36`** | `+66.94` |
| **Takım Ortalama Puanı (2 kişi)** | — | — | `+80.72` | `+133.89` |
| **El Açma Oranı** | `%77.9` | `%61.2` | **`%78.5`** | **`%66.5`** (+5.3 puan!) |
| **El Bitirme Oranı (Masada)** | `%43.3` | `%23.3` | **`%48.3`** | **`%33.3`** (+10.0 puan!) |
| **`150+` (`-202`) Açılış Oranı** | `%1.04` (5/480) | `%1.67` (8/480) | **`%1.88`** (9/480) | `%1.46` (7/480) |
| **`118–149` Puan: 150 Kovalama (`+EV` Oranı)** | `%33.3` (ort. `134.4`, **`+37.55` EV**) | `%38.9` (ort. `131.7`, `+21.95` EV) | **`%55.3`** (ort. `130.9`, **`+43.89` EV**) | `%35.1` (ort. `132.5`, `+33.59` EV) |
| **5 Çift Gelince Hemen Açma** | `%93.0` (40/43) | `%87.2` (34/39) | `%91.1` (41/45) | `%81.8` (27/33) |
| **Counterfactual Okey (Şimdi Aç vs Bekle)** | **`+6.36` EV** (%50.8) | `-0.54` EV (%44.4) | **`+13.46` EV** (%57.1) | **`+3.49` EV** (%57.1) |
| **Yandan Alma EV Kazancı (Açılış)** | **`+57.60` EV** | `+52.06` EV | `+46.15` EV | **`+60.23` EV** |
| **Yandan Alma EV Kazancı (Açıkken)** | `+24.18` EV | `+20.07` EV | `+21.74` EV | `+18.99` EV |
| **Eş El Silme Tasarrufu (Partner Wipe)** | — | — | `58/120` el (**`88.4` pt**) | `40/120` el (**`84.6` pt**) |

*Metodoloji Notu: Bu bulgular kesin Nash Dengesi değil, `PlannerAgent v2`'nin 1.920 oyuncu-eldeki CRN (Common Random Numbers) simülasyonlarından elde edilen ampirik EV eğilimleridir.*

---

## 5. Tek Tek Taş Bazlı (1–13) Atış Yüzdeleri ve Beklenen Değer (ΔEV) Analizi

Aşağıdaki tablo, 1'den 13'e kadar her taşın **açmadan önce** ve **açtıktan sonra** atılma yüzdesini ve o taşı atmak yerine elde tutmanın / yanlış taş atmanın ortalama CRN skor maliyetini (**Ort. ΔEV**, puan) 4 mod boyunca gösterir:

| Taş | Tekli Düz (Açm. / Açık / ΔEV) | Tekli Katl. (Açm. / Açık / ΔEV) | Eşli Düz (Açm. / Açık / ΔEV) | Eşli Katl. (Açm. / Açık / ΔEV) | Matematiksel Rol |
|---:|---:|---:|---:|---:|---|
| **1** | `%12.15` / `%1.95` / `+6.76` | `%14.12` / `%0.82` / `+6.17` | **`%14.36`** / `%1.63` / `+7.73` | `%13.90` / `%1.41` / `+5.74` | Açmadan ilk yakılan uç taş; açtıktan sonra en ucuz saklamalık |
| **2** | `%10.28` / `%1.95` / `+7.32` | `%10.64` / `%1.73` / `+5.45` | `%9.61` / `%2.20` / `+6.80` | `%10.42` / `%2.51` / `+5.78` | 101 katkısı çok düşük; açmadan erken yakılır |
| **3** | `%6.74` / `%3.25` / `+7.12` | `%6.55` / `%3.12` / `+6.12` | `%6.77` / `%2.77` / `+7.41` | `%5.62` / `%3.14` / `+6.95` | 6 kombinasyonlu iç taş; düşük 101 katkısı |
| **4** | `%6.21` / `%3.39` / `+6.61` | `%5.93` / `%4.85` / `+6.19` | `%6.77` / `%4.04` / `+6.80` | `%6.06` / `%4.08` / `+5.88` | Düşük–orta değer; seri bağlantısı yoksa yakılır |
| **5** | `%6.03` / `%4.69` / `+7.03` | `%5.39` / `%5.84` / `+5.82` | `%5.95` / `%4.96` / `+6.78` | `%6.13` / `%6.04` / `+5.87` | Orta merkezilik: rakibe seri bağlama riski yükselir |
| **6** | `%6.29` / `%6.78` / `+6.45` | `%6.07` / `%7.07` / `+6.13` | `%6.04` / `%6.17` / `+6.54` | `%6.36` / `%8.16` / `+5.92` | Merkez taş — 6 kombinasyon |
| **7** | `%6.47` / `%8.37` / `+5.16` | `%5.46` / `%10.03` / `+5.51` | `%6.31` / `%8.51` / `+6.66` | `%5.99` / `%9.02` / `+6.55` | Merkez taş — yüksek per esnekliği |
| **8** | `%5.67` / `%8.73` / `+7.39` | `%6.14` / `%10.61` / `+5.25` | `%6.22` / `%9.65` / `+6.87` | `%6.87` / `%9.80` / `+6.75` | Hem 101 hem rakibe yedirme eşiği |
| **9** | `%7.98` / `%10.89` / `+7.70` | `%6.89` / `%11.10` / `+6.09` | `%6.04` / `%10.35` / `+7.78` | `%6.50` / `%9.65` / `+6.29` | Açmadan korunur; açtıktan sonra hızla elden çıkarılır |
| **10** | `%6.21` / `%11.26` / `+8.79` | `%7.16` / `%10.86` / `+6.42` | `%7.23` / `%11.91` / `+8.41` | `%7.39` / `%10.20` / `+7.58` | 101 ve 150 motoru; açtıktan sonra ağır yük |
| **11** | `%7.36` / **`%14.72`** / `+7.80` | `%8.46` / **`%12.34`** / `+7.81` | `%7.23` / `%12.27` / `+9.79` | `%7.76` / **`%12.08`** / `+8.46` | 6 kombinasyon + yüksek puan; açtıktan sonra 1 numaralı yük |
| **12** | `%9.13` / `%12.63` / `+9.57` | `%7.91` / `%10.94` / `+8.53` | `%8.23` / **`%13.55`** / **`+10.63`** | `%8.28` / **`%12.08`** / `+8.34` | Uca yakın (5 kombinasyon); izole kalırsa açtıktan sonra ilk atılır |
| **13** | `%9.49` / `%11.40` / `+9.27` | `%9.28` / `%10.69` / `+7.71` | `%9.24` / `%11.99` / `+8.64` | `%8.72` / `%11.84` / **`+9.30`** | **13 Paradoksu:** 4 kombinasyonlu tek taraflı uç taş; izole 13 atmak 9–11'den güvenli |

> **Önemli Gözlem — Açmadan Önce vs Açtıktan Sonra Tam Tersine Dönen Eğri:**
> - **Açmadan önce:** `1–2` taşları toplam atışların **`%22.4 – %24.8`**'ini oluştururken `5–8` taşları yalnızca `%23–25` civarında kalır (101/150 barajına ulaşmak için yüksek ve orta-yüksek bağlantılar korunur).
> - **Açtıktan sonra:** Strateji **%100 tersine döner**: `10–13` taşları toplam atışların **`%44.8 – %50.0`**'ini oluşturur; `1–2` taşları ise sadece **`%2.5 – %3.9`** atılır! Açtıktan sonra elde yüksek ölü taş (`10–13`) tutup düşük taş (`1–4`) atmak el sonu cezasını doğrudan şişirir.

---

## 6. 101 Okey Matematiksel Strateji El Kitabı (EV & Olasılık Teoremleri)

### 6.1. Oyunun Temel Kısıtı: Kısa Ufuk ve Ödeme Asimetrisi
- **Çekiş Ufku:** 106 taşın 85'i dağıtılır ($22+21+21+21$). Ortada yalnızca $D = 21$ taş kalır; her oyuncunun el boyunca göreceği maksimum çekiş sayısı:

$$k = \left\lfloor \frac{D}{4} \right\rfloor \approx 5 \text{ çekiş}$$

- **Ödeme Asimetrisi:** El açamamanın cezası $+202$, açıp elde taş kalmasının tipik maliyeti $+25 \text{ ile } +55$, bitmenin ödülü $-101$ (Elden/Okeyle $-202$), **`150+` açılışın ödülü `-202`**'dir.

---

### 6.2. Teorem 1: `150+` Açılış Bonusu (`-202`) Kovalama Eşitliği (Düz vs Katlamalı)
Elinde $S \in [120, 149]$ puanlık açılabilir bir el varken **şimdi açmak** ile **1 tur bekleyip `150+` (`-202`) kovalamak** arasındaki EV farkı:
- $p_{150}$: 1 çekişte elin $150+$ puana çıkma olasılığı,
- $q_{\text{kilit}}$: Katlamalıda rakibin senden önce $S$'den yüksek açıp seni kilitleme olasılığı,
- $q_{\text{bit}}$: Bir rakibin o turda bitme olasılığı (açık rakip $\le 3$ taşsa yüksektir).

Beklemenin kârlı olma şartı:

$$p_{150} \cdot (-202) + (1 - p_{150}) \cdot \Big( (q_{\text{kilit}} + q_{\text{bit}}) \cdot (202 - D_{\text{açık}}) \Big) < 0$$

- **Düz 101'de ($q_{\text{kilit}} = 0$):** Baraj asla `101`'in üstüne çıkmaz! Eğer masada bitmeye yakın açık rakip yoksa ($q_{\text{bit}} \approx 0$), **`130+` puanlık bir elde 1 tur beklemek sadece $p_{150} \ge %10–15$ ihtimalle bile net `+37` ile `+44` puan `+EV`** üretir (özellikle Eşli Düz'de `%55.3` oranla beklemek kârlıdır).
- **Katlamalıda ($q_{\text{kilit}} > 0$):** Rakibin senden yüksek açıp seni `+202`'ye kilitleme riski devreye girer. Bu yüzden Katlamalıda **`138` puanın altında `150` kovalamak `-EV`'dir**; yalnızca `≥ 138` puan, yerde `≥ 14` taş ve yüksek out sayısı varken 1 tur beklenmelidir.

---

### 6.3. Teorem 2: Asimetrik Eşli Katlamalı Baraj & Eş El Silme (*Partner Wipe*) Etkisi
Takımlı (Eşli) modda iki kural oyunun matematiğini kökten değiştirir:
1. **Asimetrik Baraj (Sadece Rakipler Yükselir):** Eşin `140` açtığında senin barajın hâlâ **`101`** kalır, iki rakip ise **`141`** açmak zorunda kalır. Bu tek kural, Katlamalıda el açma oranını **`%61.2 → %66.5`**'e, bitirme oranını ise **`%23.3 → %33.3`**'e sıçratır!
   - **Taktik Sonuç:** Eşli Katlamalıda ilk yüksek açılış (`125–145` puan) **tekli oyundakinden iki kat değerlidir**; çünkü eşine sıfır zarar vererek iki rakibi birden kilitler!
2. **Eş El Silme (*Partner Hand-Wipe*):** Bir oyuncu bittiğinde eşinin elindeki tüm taş cezası (`0` puan) silinir. Simülasyonlarımızda biten ellerde eşin elinden ortalama **`88.4` puan (Eşli Düz)** ve **`84.6` puan (Eşli Katlamalı)** silinmiştir!
   - **Taktik Sonuç:** Eşin açmamış bile olsa (`+202` riski altında), senin bitmeye yakın olman (`≤ 3` taş) takımına tek hamlede **$-101$ (senin bitişin) $- 202$ (eşin silinen cezası) $= -303$ puanlık** devasa bir salınım kazandırır. Eşli oyunda **hız ve bitiş**, tekli oyundan çok daha değerlidir!

---

### 6.4. Teorem 3: Taş Bağlanabilirliği ve "13 Paradoksu"
`12-13-1` yasağı yüzünden bir taşın rakip elinde 3'lü per tamamlama kombinasyon sayısı:
- **Grup (Set):** Her sayı için $\binom{3}{2} = 3$ farklı 3'lü grup.
- **Seri (Run):**
  - **`1` ve `13` (Uç taşlar):** Yalnızca **1 seri** (`1-2-3` veya `11-12-13`) → **Toplam 4 kombinasyon**.
  - **`2` ve `12`:** **2 seri** → **Toplam 5 kombinasyon**.
  - **`3–11` (İç taşlar):** **3 seri** → **Toplam 6 kombinasyon**.

**Sonuç:** Açtıktan sonra izole bir `13` atmak, hem elden en büyük puan yükünü (`-13` puan) indirir hem de yalnızca 4 kombinasyonla rakibe en az seri bağlantısı veren yüksek taştır! Buna karşılık `5–9` arası canlı iç taşlar (6 kombinasyon) sağındaki rakibe seri/per bağlatma ihtimali en yüksek taşlardır.

---

### 6.5. Teorem 4: Hipergeometrik "Out" Tablosu & 5 Çift Pivotu
Kapalı $U$ taş içinden seni açılışa ulaştıracak $m$ tane *out* taş varsa, kalan $k$ çekişte en az birini çekme olasılığı:

$$P(\text{seri}) = 1 - \frac{\binom{U - m}{k}}{\binom{U}{k}}$$

| Kalan Çekiş ($k$) | Kapalı Taş ($U$) | $m=2$ Out | $m=4$ Out | $m=6$ Out | $m=8$ Out |
|---:|---:|---:|---:|---:|---:|
| $k=5$ (Oyun başı) | 75 | `%13.0` | `%24.6` | `%34.9` | `%44.0` |
| $k=3$ (Orta oyun) | 65 | `%9.1` | `%17.6` | `%25.6` | `%33.0` |
| $k=1$ (Son tur) | 55 | `%3.6` | `%7.3` | `%10.9` | `%14.5` |

**5 Çift Varken Seri Bekleme Şartı:** Çift açtığında elinde kalacak puan $D_{\text{çift}}$ (el sonu ceza $2 D_{\text{çift}}$), seri açarsan kalacak puan $D_{\text{seri}}$ olsun:

$$P(\text{seri}) \cdot D_{\text{seri}} + \big(1 - P(\text{seri})\big) \cdot 202 < 2 D_{\text{çift}} \implies P_{\min} = \frac{202 - 2 D_{\text{çift}}}{202 - D_{\text{seri}}}$$

- **Ampirik Doğrulama:** 4 modun tamamında `5` çift geldiğinde **`%81.8 – %93.0`** oranında **hemen çift açılmıştır**. Sadece elde `≥ 85–95` seri puanı **ve** yerde `≥ 17–19` taş varsa 1 tur seri beklenir.

---

### 6.6. Teorem 5: Counterfactual Okey Teoremi (Harca ve Aç vs Sakla ve Bekle)
Aynı elde, Okey'i harcayarak şu an açabilmek (**Aksiyon A**) ile Okey'i elde tutup 1 tur beklemek (**Aksiyon B**) arasında yapılan kontrollü counterfactual CRN testi:
- **Tekli Düz (`n=65`):** Şimdi Aç `+15.46` vs Bekle `+21.83` → **`+6.36` puan avantaj**.
- **Takımlı Düz (`n=49`):** Şimdi Aç `+9.17` vs Bekle `+22.63` → **`+13.46` puan avantaj** (Eşli oyunda erken açıp bitmeye koşmak eşinin elini de sildiği için Okey'i harcamak çok daha kârlı!).
- **Takımlı Katlamalı (`n=56`):** Şimdi Aç `+7.38` vs Bekle `+10.87` → **`+3.49` puan avantaj**.
- **Tekli Katlamalı (`n=54`):** Şimdi Aç `+10.14` vs Bekle `+9.59` → **`-0.54` puan** (neredeyse başabaş; çünkü Okey ile 1 tur daha bekleyip `150+` (`-202`) açma ihtimali Katlamalıda küçük bir fark yaratır).

---

### 6.7. Teorem 6: Hazır Per Bozma vs İzole / Yüksek Taş Atma Eşitliği (Genel Analiz)
Elinde toplam $V_M$ puanlık hazır bir 3'lü per $M$ ve alternatif bir taş $x$ (değeri $v_x$) bulunduğunda; $M$ perini bozup içinden $v_1$ değerli bir taşı atmak (elde $R_M = V_M - v_1$ kalan yük bırakır) ile $x$ taşını atmak arasındaki kararın genel EV eşitliği **el açma durumuna ve $x$'in bağlantı potansiyeline** göre üç duruma ayrılır:

- $p_x$: Sağdaki rakibin $x$ taşını `TAKE_DISCARD` ile alma olasılığı (uç taşlarda düşük, canlı `5–9` iç taşlarda yüksek),
- $C_{\text{rakip}}(x)$: Rakibin o taşı almasının sana/takımına oluşturacağı taktiksel maliyet (açılış, işlek veya bitiş hızlanması),
- $\Delta P_{\text{aç}}$: $x$ taşını elde tutarak yeni bir $V_{\text{yeni}}$ puanlık per tamamlamanın açılış (veya `150+`) olasılığındaki net değişimi.

1. **Elini Açtıktan Sonra (`Opened`):**
   - Hazır $M$ peri doğrudan masaya inerek `0` ölü puan bırakır ve bitişe 3 taş yaklaştırır ($\Delta_{\text{bitiş}}$). Per bozmanın kârlı olma şartı:

   $$p_x \cdot C_{\text{rakip}}(x) > R_M + v_x + \Delta_{\text{bitiş}}$$

   - Sağdaki rakip bitmeye çok yakın değilse ($\le 2$ taş) sol taraf sağ taraftan her zaman küçüktür. **Açtıktan sonra hazır per bozulmaz; yüksek ölü taş doğrudan atılır.**

2. **Elini Açmadan Önce — Alternatif Taş $x$ İzole İse ($\Delta P_{\text{aç}}(x) \approx 0$):**
   - Sırf rakibe gitmesin diye hazır bir peri bozmanın şartı:

   $$p_x \cdot C_{\text{rakip}}(x) > P_{\text{aç}} \cdot (R_M + v_x) + \Delta P_{\text{aç}}(V_M) \cdot (202 - D_{\text{açık}})$$

   - Hazır perini bozmak hem kendi açılış puanından $V_M$ eksiltir hem de açtıktan sonra elde ölü yük bırakır. **Yalnızca son turlarda sağdaki rakibin açış/bitiş için kritik bir merkez taşı (`5–11`) beklediği net okunuyorsa savunma amaçlı per bozulur; normal akışta izole taş (özellikle uç taşlar) atılır.**

3. **Elini Açmadan Önce — Alternatif Taş $x$ Yüksek Puanlı Bir Bağlantının Parçasıysa ($V_{\text{yeni}} \gg V_M$):**
   - Elinde düşük puanlı bir hazır per ($V_M$ küçük) varken, $x$ taşı yüksek puanlı bir 2'li bağlantıya (`30–39` puanlık per potansiyeli) aitse, $M$'den uç bir taşı feda edip $x$'i korumanın şartı:

   $$\Delta P_{\text{aç}}(V_{\text{yeni}} - V_M) \cdot (202 - D_{\text{açık}}) > P_{\text{aç}} \cdot R_M$$

   - `101` veya `150+` barajına ulaşmak için yüksek puanlı per potansiyeli düşük puanlı hazır perin çok üzerindeyse, düşük perden taş yakmak **kendi açılış olasılığını maksimize ettiği için net `+EV`'dir**.

---

### 6.8. Özet Altın Kurallar (Nasıl Oynanmalı, Nelere Dikkat Edilmeli?)
1. **101 Açılış & `150+` (`-202`) Disiplini:**
   - **Düz 101'de:** `101–127` puan varsa hemen aç. **`128–149` puan** varsa ve yerde `≥ 10` taş kalmışsa (bitmeye yakın rakip yoksa) **`150+` (`-202`) için 1 tur bekle** (`+37` ile `+44` EV!).
   - **Katlamalıda:** `101–137` puan arası bekleme, **hemen aç** (yoksa rakip barajı yükseltip seni `+202`'ye kilitler!). Yalnızca **`≥ 138` puan ve yerde `≥ 14` taş** varken 1 tur 150 kovala.
2. **Takımlı (Eşli) Modda Altın Taktikler:**
   - **Eşli Katlamalıda yüksek açılış (`125–145`) silah gibidir:** Eşin yine `101` açabilir ama iki rakip birden kilitlenir.
   - **Bitme yarışı her şeyden önemlidir:** Bitirdiğinde eşinin elinden ortalama **`85–88` puan** (açmadıysa `202` puan!) silinir. Okey'i saklayıp fantezi yapmak yerine harcayıp aç ve bitmeye koş (`+13.46` EV).
3. **Taş Atma Sırası (Açmadan Önce vs Açtıktan Sonra):**
   - **Açmadan önce:** Önce bağlantısız **`1–3`**'leri yak (`101/150` katkıları yok). Yüksek (`9–13`) taşların bağlantılılarını koru.
   - **Açtıktan sonra:** **Hemen en yüksek ölü taşları (`13, 12, 11, 10`) boşalt** (toplam atışların ~%48'i); **`1–3`**'leri elde tut. Eşit değerde iki taş varsa canlı merkez taş (`5–9`) yerine uç taş (`13, 12`) at.
4. **Yandan Taş Alma (`TAKE_DISCARD`):**
   - Açılış için soldan taş almak kör çekişe göre **`+46` ile `+60` puan EV** kazandırır — neredeyse her zaman al.
   - Açtıktan sonra işlek/per için soldan taş almak **`+19` ile `+24` puan EV** kazandırır — hızla el boşalt.
5. **5 Çift Geldiğinde:** Yerde `≥ 18` taş ve elinde `≥ 90` seri puanı yoksa bekleme; **hemen çift aç**.

---

## 7. Kurulum ve Çalıştırma

### Gereksinimler
```bash
pip install numpy torch fastapi uvicorn pydantic pytest
```

### Testleri Çalıştırma (`32/32` birim testi)
```bash
pytest -q
```

### Web Arayüzünü Başlatma (Oyna & Seyret — Tekli/Eşli, Düz/Katlamalı)
```bash
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```
Tarayıcıda `http://127.0.0.1:8000` adresini açarak `PlannerAgent v2` veya `HeuristicAgent` ile oynayabilir ya da 4 botu **Eşli / Katlamalı** modlarda canlı izleyebilirsiniz.

### Komut Satırı Eğitim, Turnuva ve Strateji Analizi
```bash
# 4 modda PolicyValueNet v2 CUDA eğitimi
python -m ml.train_supervised --games 2400 --epochs 18 --out checkpoints/pv_net_v2.pt

# PlannerAgent v2 vs 3x Heuristic turnuvası
python benchmark.py --agent planner --rounds 60 --rollouts 80 --katlamali

# Strateji & EV analizi (Tekli/Eşli × Düz/Katlamalı)
python analyze_strategy.py --rounds 120 --scenarios 40
python analyze_strategy.py --rounds 120 --scenarios 40 --katlamali
python analyze_strategy.py --rounds 120 --scenarios 40 --team-mode
python analyze_strategy.py --rounds 120 --scenarios 40 --katlamali --team-mode
```
