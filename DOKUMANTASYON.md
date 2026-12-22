# NMF – Dokümantasyon

Bu belge projenin matematiğini ve kodunu açıklar. Hedef, `nmf.py` dosyasını ilk kez açan birinin her satırın neden orada olduğunu anlayabilmesidir. Formüller LaTeX ile yazılmıştır; Obsidian, VS Code önizlemesi ve GitHub bunları düzgün gösterir.

## 1. Proje ne yapıyor

400 yüz fotoğrafından oluşan bir veri kümesini, az sayıda "temel desen" ve bu desenlerin her yüzdeki ağırlıkları olarak ikiye ayırır. Ayırma işlemi Negatif Olmayan Matris Ayrıştırması (NMF) ile yapılır ve algoritma hazır bir NMF kütüphanesi kullanılmadan, yalnızca NumPy ile yazılmıştır.

| Dosya | İçerik |
|---|---|
| `nmf.py` | Bütün kod (veri yükleme, NMF, PCA kıyası, çizimler) |
| `outputs/` | Kodun ürettiği görseller ve `sonuclar.txt` |
| `DOKUMANTASYON.md` | Bu belge |

Çalıştırma (çıktı klasörü göreli yol olduğu için komut proje klasöründen verilmelidir):

```
python nmf.py
```

Gereken paketler: `numpy`, `matplotlib`, `scikit-learn`. scikit-learn yalnızca veri kümesini indirmek için kullanılır; ilk çalıştırmada Olivetti Faces internetten indirilir (yaklaşık 1,4 MB), sonrakilerde diskten okunur. Çalışma süresi birkaç dakikayı geçmez; en uzun kısım NMF'dir (bu bilgisayarda $k = 10$ için tek bir NMF çalıştırması yaklaşık 20 saniye sürmüştür).

## 2. Veri

Olivetti Faces: 40 kişinin 10'ar fotoğrafı, toplam 400 görüntü, her biri 64×64 gri tonlamalı.

Her görüntü satır satır açılarak 4096 elemanlı bir vektöre çevrilir. 400 vektör alt alta dizilince veri matrisi elde edilir:

$$X \in \mathbb{R}^{400 \times 4096}, \qquad X_{ij} = \text{i. yüzün j. pikselinin parlaklığı}$$

Normalizasyon min–max ile yapılır:

$$X \leftarrow \frac{X - \min(X)}{\max(X) - \min(X)}$$

Minimum ve maksimum bütün matris üzerinden alınır, yani her piksel aynı ölçekle dönüştürülür ve görüntüler arasındaki parlaklık farkı korunur. Sonuçta 0 siyah, 1 beyazdır. NMF için önemli olan nokta, verinin negatif eleman içermemesidir.

## 3. Matematik

### 3.1 Problem

$n = 400$ örnek, $m = 4096$ piksel ve seçilen bileşen sayısı $k$ için şu iki matris aranır:

$$X \approx WH, \qquad W \in \mathbb{R}^{n \times k},\; H \in \mathbb{R}^{k \times m},\; W \ge 0,\; H \ge 0$$

Bunu tek bir yüz için yazmak anlamayı kolaylaştırır. $x_i$, $X$'in i. satırı (bir yüz) ve $h_j$, $H$'nin j. satırı olsun:

$$x_i \approx \sum_{j=1}^{k} W_{ij}\, h_j$$

- $h_j$ 4096 elemanlıdır, yani kendisi de 64×64 bir görüntü olarak çizilebilir. Bunlara **temel desen** denir. Desenler bütün yüzler için ortaktır.
- $W_{ij}$, i. yüzde j. desenden ne kadar bulunduğunu söyleyen tek bir sayıdır. $W$'nin her satırı bir yüzün "tarifidir".

Örnek ($k = 5$, `seed = 0`): 0. yüzün ağırlıkları $W_{0} = (1{,}34;\ 0{,}63;\ 0{,}68;\ 0{,}72;\ 0{,}11)$'dir. Bu yüz en çok birinci desenden, en az beşinci desenden oluşur.

Her yüz 4096 sayı yerine $k$ sayıyla temsil edilmiş olur. Saklanan toplam sayı $400 \times 4096 = 1\,638\,400$ iken, $k = 10$ için $400 \times 10 + 10 \times 4096 = 44\,960$'a iner.

Negatif olmama kısıtının anlamı şudur: ağırlıklar negatif olamayacağı için bir yüz, desenlerin yalnızca **üst üste eklenmesiyle** kurulur. Bir desenin eklediği parlaklığı başka bir desen geri alamaz.

### 3.2 Amaç fonksiyonu

Yaklaşımın ne kadar iyi olduğu, fark matrisinin Frobenius normuyla ölçülür:

$$f(W, H) = \tfrac{1}{2}\,\lVert X - WH \rVert_F^2 = \tfrac{1}{2} \sum_{i,j} \big(X_{ij} - (WH)_{ij}\big)^2$$

NMF, $W \ge 0$ ve $H \ge 0$ koşulu altında $f$'yi küçültmeye çalışır. Bu problem $W$ ve $H$ birlikte düşünüldüğünde dışbükey değildir; bu yüzden kapalı bir çözümü yoktur ve yinelemeli olarak çözülür. Bulunan çözüm yerel bir minimumdur ve başlangıç değerlerine bağlıdır.

### 3.3 Güncelleme kurallarının çıkışı

$f$'nin $H$'ye göre gradyanı:

$$\nabla_H f = W^\top W H - W^\top X$$

Sıradan gradyan inişinde $H \leftarrow H - \eta\, \nabla_H f$ yazılır. Buradaki sorun, sabit bir $\eta$ ile $H$'nin bazı elemanlarının negatife düşebilmesidir. Lee ve Seung adım boyunu her eleman için ayrı seçer:

$$\eta_{ab} = \frac{H_{ab}}{(W^\top W H)_{ab}}$$

Bu yerine konursa çıkarma işlemi sadeleşir:

$$H_{ab} \leftarrow H_{ab} - \frac{H_{ab}}{(W^\top W H)_{ab}} \Big( (W^\top W H)_{ab} - (W^\top X)_{ab} \Big) = H_{ab}\, \frac{(W^\top X)_{ab}}{(W^\top W H)_{ab}}$$

Aynı işlem $W$ için yapılınca ($\nabla_W f = W H H^\top - X H^\top$) iki kural elde edilir. Çarpma ve bölme eleman bazındadır:

$$W \leftarrow W \odot \frac{X H^\top}{W H H^\top}, \qquad H \leftarrow H \odot \frac{W^\top X}{W^\top W H}$$

Bunlar Lee ve Seung'un çarpımsal güncelleme kurallarıdır.

Kuralları akılda tutmanın kolay yolu: pay, hedef olan $X$'i güncellenen matrisin boyutuna getirir ($XH^\top$ ya da $W^\top X$); payda aynı ifadedir, yalnızca $X$ yerine şu anki tahmin $WH$ yazılır. Tahmin hedeften küçükse oran 1'den büyük çıkar ve eleman büyür, büyükse oran 1'den küçük çıkar ve eleman küçülür.

### 3.4 Kuralların üç özelliği

**Negatif olmama kendiliğinden korunur.** $X$, $W$ ve $H$ negatif değilse pay da payda da negatif değildir. Negatif olmayan bir sayı negatif olmayan bir oranla çarpılınca sonuç negatif olamaz. Bu yüzden kodda kırpma ya da izdüşüm adımı yoktur.

**Hata artmaz.** Lee ve Seung (2001), bu kurallar altında $f$'nin hiçbir adımda artmadığını kanıtlamıştır. Bu özellik kodun doğruluğunu sınamak için de kullanılabilir: hata bir adımda bile artıyorsa kuralda yanlışlık vardır.

**Durağan noktada güncelleme durur.** Gradyan sıfırsa $W^\top X = W^\top W H$ olur, oran 1'e eşitlenir ve $H$ değişmez.

Bir yan etkisi de vardır: tam olarak sıfır olan bir eleman bir daha sıfırdan çıkamaz (sıfır çarpı herhangi bir oran sıfırdır). Başlangıç değerlerinin kesinlikle pozitif seçilmesinin nedeni budur.

### 3.5 Çözüm tek değildir

Herhangi bir pozitif köşegen matris $D$ için $WH = (WD)(D^{-1}H)$ olur; yani bir desenin parlaklığı iki katına çıkarılıp ağırlığı yarıya indirilirse çarpım değişmez. Bileşenlerin sırası da keyfidir. Bu yüzden:

- $W$ ve $H$ içindeki sayıların mutlak büyüklüğü tek başına anlam taşımaz, oranlar anlam taşır.
- Farklı `seed` değerleri farklı sırada ve biraz farklı desenler üretir.
- PCA'daki gibi "birinci bileşen en önemlisi" sıralaması yoktur.

### 3.6 Hata ölçüsü

Farklı $k$ değerlerini karşılaştırmak için göreli hata kullanılır:

$$e = \frac{\lVert X - WH \rVert_F}{\lVert X \rVert_F}$$

0 kusursuz yeniden oluşturma demektir. 0,15 değeri, farkın normunun verinin normunun %15'i olduğunu söyler. Bölme yapılmasaydı değer verinin büyüklüğüne bağlı olurdu ve tek başına yorumlanamazdı ($k = 10$ PCA için bölmesiz değer yaklaşık 104'tür).

### 3.7 PCA ve SVD ile ilişki

SVD, $X = U \Sigma V^\top$ ayrışımını verir. İlk $k$ tekil değer ve vektör alınırsa elde edilen $X_k$, rankı $k$ olan matrisler içinde $X$'e Frobenius normunda en yakın olanıdır (Eckart–Young teoremi). NMF de rankı en fazla $k$ olan bir yaklaşım ürettiği için, aynı $k$'de NMF hatası kesik SVD hatasından küçük olamaz.

PCA, verinin önce ortalamasını çıkarıp sonra SVD uygulamaktır:

$$X - \bar{x} = U \Sigma V^\top, \qquad X \approx \bar{x} + U_k \Sigma_k V_k^\top$$

$V_k^\top$'nin satırları PCA bileşenleridir (yüz verisinde "özyüzler"). NMF ile eşleştirilirse $U_k \Sigma_k$ matrisi $W$'nin (400×k), $V_k^\top$ matrisi $H$'nin (k×4096) karşılığıdır; PCA bunlara ek olarak ortalama yüzü $\bar{x}$ kullanır.

| | NMF | PCA / SVD |
|---|---|---|
| Kısıt | $W, H \ge 0$ | Bileşenler birbirine dik |
| Bileşenlerin işareti | Hep pozitif | Pozitif ve negatif karışık |
| Yüzün kuruluşu | Desenler yalnızca eklenir | Desenler eklenir ve çıkarılır |
| Çözüm | Yinelemeli, yerel minimum, başlangıca bağlı | Kapalı biçimli, tek (işaret dışında) |
| Bileşen sırası | Yok | Açıklanan varyansa göre sıralı |
| Aynı $k$'de hata | Biraz daha yüksek | Mümkün olan en düşük |

## 4. Kod

Kodun tamamı `nmf.py` içindedir (87 satır). Değişken ve fonksiyon adları Türkçedir. Kod bilerek kısa tutulmuştur: ayarlar ayrı sabitlere bölünmeden kullanıldıkları yerde yazılmış, her önemli satırın yanına kısa bir yorum eklenmiştir.

### 4.1 Sabit ve ayarlar

Dosyada tek bir sabit vardır:

| Sabit | Değer | Açıklama |
|---|---|---|
| `EPS` | `1e-10` | Paydalara ve başlangıç değerlerine eklenen küçük sayı (adı "epsilon"dan gelir) |

Diğer ayarlar kullanıldıkları yerde yazılıdır:

| Ayar | Değer | Nerede |
|---|---|---|
| Denenen $k$ değerleri | `[5, 10, 20]` | `main()` içindeki döngü |
| İterasyon sayısı | `1000` | `nmf()` varsayılan parametresi |
| Rastgele başlangıç tohumu | `0` | `nmf()` varsayılan parametresi |
| Örnek yüzler | `[0, 50, 120, 200, 310]` | `main()`, yeniden oluşturma görseli için; farklı kişilere ait |
| Çıktı klasörü | `outputs/` | Komutun verildiği klasöre göre (göreli yol) |
| Görüntü boyutu | `64 × 64` | `ciz()` içinde |

### 4.2 `veri_yukle()`

`fetch_olivetti_faces()` ile veriyi alır, `.data` özelliğini (her yüz 4096 elemanlı satır olarak açılmış hâlde) `float64`'e çevirir ve 2. bölümdeki min–max normalizasyonu uygular. Tek değer döndürür: $X$ matrisi (400×4096). Veri kümesindeki kişi numaraları (`.target`) kullanılmaz; NMF gözetimsiz bir yöntemdir.

Veri kümesi zaten [0,1] aralığında gelir (ham verinin en küçük değeri 0,0, en büyüğü 1,0'dır). Normalizasyon satırı yine de yazılmıştır, çünkü başka bir veri kümesine geçildiğinde de verinin [0,1] aralığında olmasını sağlar.

### 4.3 `hata(X, Y)`

3.6'daki formül. `np.linalg.norm` matris verildiğinde varsayılan olarak Frobenius normunu hesaplar. Payda her zaman orijinal veri $X$'tir. Hem `nmf()` içinde her iterasyonda hem de `main()` içinde PCA sonucunu ölçmek için kullanılır; iki yöntemin aynı fonksiyonla ölçülmesi karşılaştırmayı adil kılar.

### 4.4 `nmf(X, k, iterasyon=1000, seed=0)`

Projenin çekirdeği. Formül–kod eşlemesi:

| Matematik | Kod |
|---|---|
| $W \leftarrow W \odot \dfrac{X H^\top}{W H H^\top}$ | `W *= (X @ H.T) / (W @ (H @ H.T) + EPS)` |
| $H \leftarrow H \odot \dfrac{W^\top X}{W^\top W H}$ | `H *= (W.T @ X) / (W.T @ W @ H + EPS)` |

`@` matris çarpımı, `*` ve `/` eleman bazında işlemdir. `.T` devriktir (transpoz). W satırında yalnızca `H.T`, H satırında yalnızca `W.T` geçer.

Boyutlar ($k = 10$ için): `X @ H.T` (400×4096)(4096×10) = 400×10, `H @ H.T` 10×10, `W.T @ X` (10×400)(400×4096) = 10×4096. Her oran, güncellediği matrisle aynı boyuttadır.

Dikkat edilecek noktalar:

- **Başlangıç.** `W` ve `H`, $[0, 1)$ aralığından rastgele sayılarla doldurulup `olcek = sqrt(X.mean() / k)` ile çarpılır ve sonlarına `EPS` eklenir. Bu satır üç şeyi garanti eder:
  - *Pozitif:* güncelleme kuralı işareti koruduğu için negatif başlayan bir eleman negatif kalırdı.
  - *Sıfırdan farklı:* sıfır başlayan bir eleman hiç değişmezdi (3.4). $W$ tamamen sıfırla başlatıldığında hata 1,0'da takılı kalır.
  - *Rastgele:* bütün desenler aynı değerle başlasaydı aynı biçimde güncellenir ve birbirinin kopyası kalırlardı. Denendiğinde ($k = 10$, bütün elemanlar aynı başlangıç değeriyle) ilk yaklaşık 200 iterasyon boyunca 10 desen birebir aynı kalmış, hata $k = 1$ ile aynı (0,2139) olmuş; yuvarlama hataları simetriyi ancak sonradan kırmış ve son hata 0,1932'de kalmıştır (rastgele başlangıçla 0,1450).

  `olcek`, `W @ H` çarpımının başlangıçta $X$ ile aynı mertebede olması içindir (ortalaması $X$'in ortalamasının dörtte biri kadar çıkar). Zorunlu değildir: kaldırıldığında son hata değişmez (0,1450), çünkü ilk güncelleme ölçeği kendiliğinden düzeltir.
- **Parantezlerin yeri.** `W @ (H @ H.T)` yazımında önce $k \times k$ boyutlu küçük matris hesaplanır. `@` soldan sağa işlendiği için parantez olmasaydı önce `W @ H` hesaplanır ve arada 400×4096 boyutlu matris oluşurdu; sonuç aynı, işlem yükü daha fazla olurdu. `W.T @ W @ H` ifadesinde ise soldan sağa işleme zaten önce $k \times k$ boyutlu `W.T @ W`'yi hesaplar, parantez gerekmez.
- **Sıra.** Güncellemeler dönüşümlüdür: önce `W` güncellenir, `H` güncellenirken yeni `W` kullanılır. Önce `H` sonra `W` güncellense de sonuç aynı çıkar (0,1450). İki matris eski değerlerle aynı anda güncellenirse (örneğin `W, H = ..., ...` biçiminde tek satırda) hata artmama garantisi bozulur: hata 1000 adımda 499 kez artmış ve 0,7393'te kalmıştır.
- **`EPS`.** Paydanın sıfır olması durumunda bölme hatasını önler. Bu veride paydalar hiç sıfıra düşmediği için `EPS` kaldırıldığında sonuç değişmez; bir güvenlik önlemidir. $10^{-10}$ değeri sonuçları ölçülebilir biçimde değiştirmeyecek kadar küçüktür. İşaretinin unutulması ($10^{10}$) ise her şeyi bozar: başlangıç değerleri ve paydalar bu sayıya boğulur, $W$ ve $H$ sıfıra çöker ve hata 1,0'da kalır.
- **Durma ölçütü.** Yoktur; döngü sabit sayıda döner. Tur numarası kullanılmadığı için döngü değişkeni `_` olarak yazılmıştır. Her adımın hatası `hatalar` listesine eklenir, yakınsama bu listeden çizilen eğriyle gözle denetlenir.

Dönüş değerleri: `W` (400×k), `H` (k×4096) ve `hatalar` (uzunluğu `iterasyon` olan liste).

### 4.5 `pca(X, k)`

Yalnızca karşılaştırma içindir. Adımlar: ortala → SVD → ilk $k$ bileşeni al → geri çarp → ortalamayı ekle.

```python
ortalama = X.mean(axis=0)
U, S, Vt = np.linalg.svd(X - ortalama, full_matrices=False)
return Vt[:k], U[:, :k] * S[:k] @ Vt[:k] + ortalama
```

- `X.mean(axis=0)` her piksel için 400 yüzün ortalamasını alır; sonuç 4096 elemanlı "ortalama yüz"dür. `X - ortalama` bu vektörü her satırdan çıkarır (NumPy yayınlaması).
- `np.linalg.svd` üç değer döndürür: `U` (400×400), `S` (400 tekil değer, büyükten küçüğe sıralı) ve `Vt` (400×4096, satırları bileşenler). `full_matrices=False` seçeneği, 4096×4096 boyutlu gereksiz matrisin hesaplanmasını engeller; sonuç değişmez, süre bu bilgisayarda yaklaşık 4 saniyeden 0,4 saniyeye iner.
- İlk dönüş değeri `Vt[:k]`, en çok varyansı açıklayan ilk $k$ bileşendir.
- `U[:, :k] * S[:k]`, $U_k \Sigma_k$ çarpımıdır (her sütun kendi tekil değeriyle çarpılır; `U[:, :k] @ np.diag(S[:k])` ile aynıdır). `*` ve `@` aynı önceliktedir ve soldan sağa işlenir, `+ ortalama` en son yapılır. Fonksiyon ortalamayla başlar ve ortalamayla biter: `+ ortalama` unutulursa hata 0,1419 yerine 0,9806 çıkar.

### 4.6 `ciz(goruntuler, baslik, dosya, cmap="gray")`

Verilen vektörleri 64×64'e çevirip 5 sütunlu bir ızgarada çizer ve `outputs/` altına PNG olarak (150 dpi) kaydeder.

- Satır sayısı `len(goruntuler) // 5`'tir; görüntü sayısının 5'in katı olması beklenir (bkz. 7. bölüm).
- Her görüntü kendi en büyük mutlak değerine göre ölçeklenir (`sinir`). 3.5'te anlatılan ölçek belirsizliği yüzünden bileşenleri ortak bir skalayla çizmek anlamsız olurdu.
- Görüntüde negatif değer yoksa (NMF desenleri, yüzler) renk skalası 0'dan başlar. Negatif değer varsa (PCA bileşenleri) skala sıfır etrafında simetrik tutulur; `RdBu_r` renk haritasıyla beyaz sıfırı, kırmızı pozitifi, mavi negatifi gösterir.

### 4.7 `main()`

Akış:

1. `outputs/` klasörünü oluşturur, veriyi yükler, 5 örnek yüzün orijinallerini ayırır ve hata eğrisi için bir grafik açar.
2. Her $k$ (5, 10, 20) için:
   - NMF'yi ve PCA'yı çalıştırır,
   - sonuç tablosunun bir satırını hazırlar (NMF hatası, PCA hatası, seyreklik, negatif eleman oranları),
   - NMF desenlerini ve PCA bileşenlerini çizer,
   - hata eğrisini grafiğe ekler ve örnek yüzlerin yeniden oluşturulmuş hâllerini (`(W @ H)[ornek]`) biriktirir.
3. Hata eğrisi grafiğini kaydeder (yatay eksen logaritmik).
4. Orijinal ve üç $k$ ile yeniden oluşturulmuş yüzleri tek bir ızgarada çizer.
5. Tabloyu ekrana ve `outputs/sonuclar.txt` dosyasına yazar.

Tablodaki "H sıfıra yakın" sütunu şöyle hesaplanır: her bileşende, o bileşenin en büyük değerinin %5'inden küçük olan piksellerin oranı (`np.mean(H < 0.05 * H.max(axis=1, keepdims=True))`). Bileşenin ne kadar "yerel" olduğunun kaba bir ölçüsüdür. Eşiğin bileşenin kendi maksimumuna göre alınması yine ölçek belirsizliği yüzündendir. `keepdims=True`, her satırın maksimumunu k×1 biçiminde tutarak satırla karşılaştırılabilmesini sağlar.

## 5. Çıktılar nasıl okunur

| Dosya | Ne gösterir | Neye bakılır |
|---|---|---|
| `nmf_bilesenler_k5.png`, `..._k10.png`, `..._k20.png` | $H$'nin satırları | Parlak bölgeler desenin yüze eklediği parlaklıktır; siyah bölgelerde desenin katkısı yoktur |
| `pca_bilesenler_k5.png`, `..._k10.png`, `..._k20.png` | İlk $k$ PCA bileşeni | Kırmızı ve mavinin aynı bileşende birlikte bulunması, bileşenin hem ekleme hem çıkarma yaptığını gösterir |
| `yeniden_olusturma.png` | 4 satır: orijinal, $k = 5$, $k = 10$, $k = 20$; 5 sütun: 5 farklı kişi | $k$ arttıkça kişiye özgü ayrıntıların (gözlük, ağız biçimi) geri gelmesi |
| `hata_egrisi.png` | İterasyona göre göreli hata | Eğrilerin sürekli inmesi ve sonda düzleşmesi |
| `sonuclar.txt` | Sayısal özet | Aşağıdaki tablo |

## 6. Sonuçlar

`outputs/sonuclar.txt` dosyasından (1000 iterasyon, `seed = 0`):

| $k$ | NMF hatası | PCA hatası | H'de sıfıra yakın eleman | PCA bileşenlerinde negatif eleman |
|---|---|---|---|---|
| 5 | 0,1651 | 0,1634 | %8,4 | %57,2 |
| 10 | 0,1450 | 0,1419 | %15,6 | %54,3 |
| 20 | 0,1225 | 0,1177 | %26,1 | %52,1 |

NMF bileşenlerinde hiçbir $k$ için negatif eleman yoktur. PCA'nın ilk $k$ bileşeninin açıkladığı varyans oranı $k = 5$, 10 ve 20 için sırasıyla %54,4, %65,6 ve %76,3'tür.

Gözlemler:

- $k$ arttıkça hata düşer ve bileşenler seyrekleşir.
- $k = 5$'te bileşenler bulanık, bütün yüze yayılmış desenlerdir. $k = 10$ ve $k = 20$'de alın, gözlük çerçevesi, ağız çevresi ve yanaklar gibi bölgeleri öne çıkaran desenler görülür.
- Desenler birbirinden tümüyle ayrılmış "göz", "burun", "ağız" parçaları değildir; çoğu hâlâ yüzün genel hatlarını taşır. Parçalara ayırma eğilimi vardır ama $k = 20$'de bile kısmidir.
- PCA her $k$ için biraz daha düşük hata verir; NMF'nin kazancı hata değil, bileşenlerin görüntü olarak okunabilmesidir.

## 7. Doğrulama ve bilinen sınırlar

Kod yazıldıktan sonra bir kereliğine şu denetimler yapılmıştır (3 farklı $k$ × 3 farklı `seed`, toplam 9 çalıştırma; bu denetimlerin kodu `nmf.py` içinde yer almaz):

- Hata 9 çalıştırmanın hepsinde her iterasyonda azalmıştır; tek bir adımda bile artış olmamıştır (3.4'teki teoremle uyumlu).
- `W` ve `H` içinde negatif ya da tanımsız (NaN) eleman oluşmamıştır.
- NMF hatası her durumda ortalama çıkarılmamış kesik SVD hatasının üstünde kalmıştır ($k = 5$, 10, 20 için 0,1647 / 0,1427 / 0,1182); 3.7'deki alt sınırla uyumludur.
- Farklı `seed` değerleri arasında son hata en çok 0,0005 oynamıştır ($k = 10$ için `seed` 0, 1, 2 ile 0,1450 / 0,1446 / 0,1448).
- Bir desen ağırlıklarıyla elle toplandığında (`sum(W[0, j] * H[j])`) `(W @ H)[0]` ile aynı sonuç elde edilmiştir.

Bilerek olduğu gibi bırakılan noktalar (kodun kısa kalması tercih edildiği için düzeltilmemiştir):

1. **PCA kıyası birebir eşit koşullarda değildir.** PCA, $k$ bileşene ek olarak ortalama yüzü de kullanır; NMF yalnızca $k$ bileşen kullanır. Tablodaki PCA hatası bu yüzden biraz avantajlıdır. Eşit koşullu kıyas ortalama çıkarılmamış kesik SVD'dir; değerleri yukarıda verilmiştir ve sonuç değişmez (SVD yine biraz daha düşüktür).
2. **$k = 20$ tam yakınsamamıştır.** Son 100 iterasyonda hata hâlâ yaklaşık 0,0002 düşmektedir ($k = 5$'te 0,00002). İterasyon sayısı artırılırsa hata bir miktar daha iner; yorumlar değişmez.
3. **Çıktı yolu göreli yazılmıştır.** `outputs/` klasörü komutun verildiği klasörde oluşturulur. Betik başka bir klasörden çalıştırılırsa çıktılar oraya yazılır.
4. **`ciz()` 5'in katı sayıda görüntü bekler.** Görüntü sayısı 5'in katı değilse sondaki fazlalar çizilmez (7 görüntüde yalnızca ilk 5'i çizilir); 5'ten az görüntüde fonksiyon hata verir. $k$ listesi 5, 10, 20 olduğu ve yeniden oluşturma ızgarası 20 görüntü içerdiği için mevcut kullanımda sorun çıkmaz.
5. **Görüntü boyutu 64×64 olarak sabit yazılmıştır.** Başka bir görüntü veri kümesinde `ciz()` içindeki `reshape(64, 64)` değiştirilmelidir.
6. **Erken durma yoktur.** Hata değişimi küçülse de döngü 1000 adımı tamamlar.
7. **Tek başlangıç.** Raporlanan sonuçlar `seed = 0` içindir. Başka bir tohumla desenlerin sırası ve ayrıntıları değişir, hata değerleri hemen hemen aynı kalır.

## 8. Değiştirmek isteyenler için

- **Başka $k$ değerleri:** `main()` içindeki `[5, 10, 20]` listesini değiştirin. Değerlerin 5'in katı olması gerekir (7. bölüm, 4. madde).
- **Başka veri kümesi:** `veri_yukle()` fonksiyonunun negatif olmayan bir matris döndürmesi yeterlidir. Örneğin `load_digits()` için görüntü biçimi 8×8 olduğundan `ciz()` içindeki `reshape(64, 64)` ifadesi `reshape(8, 8)` yapılmalıdır. `main()` içindeki örnek indeksleri (`ornek`) de veri kümesinin boyutuna göre güncellenmelidir.
- **Metin verisi:** $X$ belge–kelime matrisi olur (örneğin TF-IDF). $H$'nin her satırında en büyük değerli sütunlar o konunun baskın kelimeleridir; çizim yerine bu kelimeler listelenir.

## 9. Kaynaklar

- D. D. Lee, H. S. Seung, "Learning the parts of objects by non-negative matrix factorization", *Nature*, 401, 788–791, 1999.
- D. D. Lee, H. S. Seung, "Algorithms for Non-negative Matrix Factorization", *Advances in Neural Information Processing Systems 13*, 2001.
- Olivetti Faces veri kümesi, AT&T Laboratories Cambridge; scikit-learn `fetch_olivetti_faces` üzerinden.
