# Proteus 8 Professional — 8-Spin OIM Çapraz Doğrulama Kılavuzu (`patch_8spin`)

> **Not:** Proteus 8 `PROSPICE.EXE` v8.13.00 doğrudan harici ham `.cir` dosyası koşturmayı desteklemediği (`SPICEINP.DLL` SDF şematik netlisti beklediği) için tüm devre elemanları, E24/E96 standart değerleri ve SPICE alt-devre dosyaları Proteus ISIS şematiğine 5 dakikada aktarılacak biçimde hazırlanmıştır.

## 1. Paket Dosyaları (`hardware_proteus/proteus/`)
- [`oim_unit_cell.sub`](oim_unit_cell.sub): 1-spin 2N3904 diferansiyel LC osilatör alt devresi (`f0 = 100 kHz`, SPICE3/ProSPICE uyumlu).
- [`oim_8spin_proteus.cir`](oim_8spin_proteus.cir): 8-spin `patch_8spin` (6-bit kuantize, E96 standart değerli) tam SPICE3 netlisti.
- [`bom_e24_8spin.csv`](bom_e24_8spin.csv): Tüm E24/E96 direnç, kapasitör, indüktör ve BJT bileşen listesi (% E24 yuvarlama hatası $\le 3.23\%$).
- [`pin_net_table_8spin.csv`](pin_net_table_8spin.csv): 8 yerel alan ($h_i$) ve 10 komşuluk ($J_{ij}$) direnç çiftinin düğüm bağlantı tablosu.

---

## 2. Adım 1 — 2-Spin Birim Hücre Doğrulaması (Önerilen Hızlı Başlangıç)
1. **Proteus 8 Professional → ISIS Schematic Capture** açın (`New Project → Default` veya `No PCB / No Firmware`).
2. **Bileşenleri Ekleyin (`P` tuşu):**
   - `2N3904` (NPN BJT), `INDUCTOR` (`0.5 mH` / `500 uH`, seri direnç özelliği `R=2.5`), `CAP` (`2.2 nF`, `330 pF`, `10 nF`, `2.2 nF`, `100 nF`), `RES` (`4.7 k`, `22 k`, `2.7 k`, `16 k`, `10 k`, `30 k`).
   - Alternatif olarak bir **5-pin alt-devre sembolü (`vp, vn, vdd, vbias, vpump`)** oluşturup `PRIMITIVE=SUBCKT`, `MODFILE=oim_unit_cell.sub`, `SPICEMODEL=OIM_CELL_2N3904` özelliklerini tanımlayabilirsiniz.
3. **Ortak Kaynaklar (`Generator Mode → DC / SINE`):**
   - `Vdd`: `DC = +5 V` (düğüm `vdd`),
   - Ortak baz öngerilim bölücüsü: `vdd --[16k]-- vbias --[10k]-- GND` + `Cdiv=100 nF` paralel (`vbias ≈ 1.92 V`),
   - `Vrefp`: `SINE`, Offset=`5 V`, Amplitude=`1.75 V`, Freq=`100 kHz`, Phase=`+90°` (`cos`),
   - `Vrefn`: `SINE`, Offset=`5 V`, Amplitude=`1.75 V`, Freq=`100 kHz`, Phase=`+270°` (`-cos`),
   - `Vshil`: `SINE`, Offset=`0 V`, Amplitude=`0.55 V`, Freq=`200 kHz`, Start Delay=`80 us`, Phase=`-43°`.
4. **2-Spin Test Bağlantısı (Spin 2 ve Spin 3 örneği):**
   - Spin 2: `vp2 --[13k]-- vrefn`, `vn2 --[13k]-- vrefp` ($h_2 < 0$).
   - Spin 3: `vp3 --[4.7k]-- vrefp`, `vn3 --[4.7k]-- vrefn` ($h_3 > 0$).
   - Aralarındaki ferromanyetik kuplaj: `vp2 --[30k]-- vp3`, `vn2 --[30k]-- vn3`.

---

## 3. Adım 2 — Tam 8-Spin Ağ (`2x4` Izgara) ve Ölçüm Alma
1. 8 adet osilatör hücresini kopyalayın (`X0..X7`), `vdd`, `vbias`, `vpump` ve `GND` etiketlerini paylaşın.
2. [`pin_net_table_8spin.csv`](pin_net_table_8spin.csv) tablosundaki 8 çift `Rhp/Rhn` ve 10 çift `Rcp/Rcn` (`30 kOhm` E24) dirençlerini bağlayın.
3. **Analiz Grafiği (`Graph Mode → ANALOGUE`):**
   - `vp0..vp7`, `vn0..vn7`, `vrefp` düğümlerine **Voltage Probe** koyun (`Vdiff_i = V(vp_i) - V(vn_i)` için grafik ifadelerini `P(vp_i)-P(vn_i)` olarak ekleyin).
   - **Stop Time:** `500u`, **Initial Conditions:** `Use Initial Conditions (UIC)` / `Max Timestep = 100n`.
   - `Space` ile grafiği çalıştırın.
4. **Beklenen Çıktı (Kesin MILP/Tam Tarama & LTspice ile Birebir Doğrulama):**
   - `420–500 us` aralığında `V(vp3)-V(vn3)`, `V(vp6)-V(vn6)`, `V(vp7)-V(vn7)` sinyalleri `V(vrefp)-V(vrefn)` ile **aynı fazda (`0°`, $s=+1$)**,
   - `0, 1, 2, 4, 5` osilatörleri ise **ters fazda (`180°`, $s=-1$)** kilitlenir $\implies$ **`s_opt = [-1, -1, -1, +1, -1, -1, +1, +1]`**.
   - **Güç Ölçümü:** `Vdd` kaynağı üzerine bir **Current Probe (`I(Vdd)`)** veya **Wattmeter** bağlayıp `Graph → Evaluate / Average` ile `50–500 us` aralığında ortalama DC güç (`~48 mW`) ölçülerek `File → Export Graph Data (CSV)` ile kaydedilebilir.
