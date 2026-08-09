# Tahap 9 — Analisis Sensitivitas dan Keterbatasan Penelitian

## 1. Tujuan dan batas inferensi

Analisis ini menilai apakah kesimpulan penelitian berubah ketika definisi kelas Brix dan unit pembagian data diubah. Empat skenario membentuk rancangan 2 × 2: E1 (Brix 15, split ruas), E2 (Brix 16, split ruas), E3 (Brix 15, split tebu), dan E4 (Brix 16, split tebu).

Perbandingan ini harus diperlakukan sebagai **analisis sensitivitas deskriptif antarskenario**, bukan estimasi kausal murni. Manifest split dibuat terpisah untuk setiap skenario sehingga perubahan ambang juga diikuti perubahan komposisi train, validation, dan test. Hanya sekitar 56–59% observasi tetap berada pada subset yang sama dalam pasangan skenario yang dibandingkan.

## 2. Sensitivitas terhadap ambang Brix

Sebanyak 228 dari 1.863 observasi (12,24%) mempunyai Brix pada rentang 15 hingga kurang dari 16 dan berubah label ketika ambang dinaikkan dari 15 menjadi 16. Perubahan yang relatif besar ini mengubah prevalensi kelas serta batas keputusan yang harus dipelajari model.

Pada split ruas, kenaikan ambang dari 15 ke 16 menurunkan balanced accuracy seluruh model. Penurunan rata-rata adalah 0,0797, dengan rentang 0,0657–0,1112. Random Forest paling sensitif (−0,1112), sedangkan SVM mempunyai penurunan terkecil (−0,0657).

Pada split tebu, penurunan rata-rata adalah 0,0413. DCN, Logistic Regression, MLP, Random Forest, dan TabNet menurun sebesar 0,0504–0,0754. Sebaliknya, KNN (+0,0149) dan SVM (+0,0186) meningkat. Pengecualian ini menunjukkan bahwa sensitivitas terhadap ambang bergantung pada model dan komposisi tebu pada test set.

Kesimpulan yang dapat dipertahankan adalah bahwa prediksi pada ambang Brix 16 umumnya lebih sulit daripada ambang 15, tetapi besar efeknya tidak dapat dipisahkan sepenuhnya dari perubahan anggota subset.

## 3. Sensitivitas terhadap unit pembagian data

Pada ambang Brix 15, balanced accuracy split tebu lebih tinggi daripada split ruas dengan selisih rata-rata 0,0325. Pada ambang Brix 16, selisih rata-rata menjadi 0,0710. Semua model menunjukkan nilai yang sama atau lebih tinggi pada skenario grouped.

Hasil tersebut **bukan bukti bahwa grouped split meningkatkan kemampuan generalisasi** dan juga bukan bukti bahwa ketergantungan antarruas tidak penting. Split ruas dan split tebu mempunyai komposisi test yang berbeda. Selain itu, test set grouped hanya mencakup 11 tebu, dibandingkan 84–90 tebu yang terwakili pada test split ruas. Sebelas tebu tersebut dapat secara kebetulan lebih mudah diprediksi. Fungsi utama grouped split tetap metodologis: mencegah ruas dari tebu yang sama muncul pada subset pelatihan dan pengujian.

Karena itu, E3–E4 lebih tepat dipandang sebagai evaluasi generalisasi ke tebu yang tidak pernah dilihat, tetapi ketidakpastiannya pada tingkat tebu relatif besar dan belum dapat diringkas secara kuat hanya dari satu pembagian.

## 4. Sensitivitas peringkat dan pemilihan model

Pemenang berubah pada setiap skenario: Random Forest pada E1, Logistic Regression pada E2, DCN pada E3, dan SVM pada E4. Korelasi peringkat antarskenario rendah, bahkan negatif pada beberapa pasangan. Kompleksitas model tidak menjamin ketahanan terhadap perubahan definisi masalah.

Logistic Regression tetap merupakan pilihan keseluruhan yang paling seimbang karena mempunyai mean rank 2,50 dan rata-rata balanced accuracy lintas skenario tertinggi (0,790). Namun, rekomendasi operasional tetap harus dinyatakan per skenario. DCN unggul secara numerik pada E3 hanya 0,0045 atas Logistic Regression, sehingga biaya model yang lebih kompleks tidak selalu terbayar oleh peningkatan prediktif yang substantif.

## 5. Stabilitas algoritmik

Variasi sepuluh seed relatif kecil pada Random Forest dan DCN, tetapi lebih besar pada MLP dan TabNet, terutama E3–E4. Simpangan baku balanced accuracy terbesar terdapat pada TabNet E4 (0,0340), diikuti MLP E4 (0,0291). Kurva pelatihan juga menunjukkan sensitivitas optimasi TabNet, termasuk overfitting setelah epoch terbaik pada E2 dan E4 serta konvergensi awal yang tidak stabil pada E3.

Sepuluh seed mengukur variasi algoritmik pada split yang sama; seed tersebut tidak mewakili sepuluh sampel data independen dan tidak mengukur sensitivitas terhadap pembagian tebu.

## 6. Keterbatasan penelitian

1. Dataset terdiri atas 1.863 ruas dari hanya 104 tebu. Observasi antarruas dalam tebu yang sama tidak independen secara biologis.
2. Evaluasi utama menggunakan satu manifest split untuk setiap skenario. Hasil, terutama E3–E4, dapat dipengaruhi komposisi tebu pada test set.
3. Test grouped hanya berisi 11 tebu sehingga interval ketidakpastian berbasis kelompok lebar dan generalisasi populasi masih terbatas.
4. Perubahan ambang Brix dan komposisi split terjadi bersamaan. Oleh sebab itu, selisih E1–E2 atau E3–E4 tidak mengisolasi efek ambang secara murni.
5. Label mutu diperoleh dengan mendikotomikan Brix kontinu. Sampel yang berdekatan dengan ambang dapat mempunyai karakteristik fisik hampir sama tetapi label berbeda; 12,24% data berubah label antara ambang 15 dan 16.
6. Lima fitur morfometrik belum mencakup varietas, umur panen, posisi batang secara eksplisit di dalam model, musim, kondisi lahan, lingkungan, maupun ketidakpastian alat ukur.
7. Data berasal dari konteks pengambilan sampel dan instrumen yang sama. Validitas eksternal terhadap kebun, varietas, musim, operator, dan alat lain belum diuji.
8. Tuning dan evaluasi dilakukan pada ruang hiperparameter yang telah ditetapkan. Hasil tidak membuktikan bahwa setiap arsitektur telah mencapai optimum global.
9. Analisis waktu dilakukan pada satu komputer CPU. Urutan efisiensi cukup informatif untuk lingkungan tersebut, tetapi latency absolut dapat berbeda pada perangkat lain.
10. Analisis statistik berpasangan mengurangi pseudo-replikasi, tetapi ukuran efektif E3–E4 tetap ditentukan oleh jumlah tebu, bukan jumlah ruas.

## 7. Eksperimen tambahan: wajib atau tidak?

Tidak diperlukan eksperimen baru untuk menyelesaikan analisis yang telah dirancang. Hasil E1–E4 sudah mendukung klaim utama bahwa performa dan model terbaik sensitif terhadap definisi label serta rancangan split, dan bahwa model kompleks tidak konsisten mengungguli model konvensional.

Untuk memperkuat naskah, satu perluasan yang paling bernilai adalah **repeated group-aware splitting atau repeated grouped cross-validation pada tingkat tebu**. Perluasan ini akan mengukur variasi akibat pemilihan tebu train/test dan memberi estimasi generalisasi yang lebih stabil. Jika tidak dilakukan, hal tersebut cukup dinyatakan sebagai keterbatasan dan arah penelitian lanjutan; jangan menggantinya dengan pengulangan seed model karena keduanya mengukur sumber variasi yang berbeda.

Analisis ambang yang lebih murni dapat dilakukan kelak dengan mempertahankan assignment tebu yang sama untuk Brix 15 dan 16. Namun, ini merupakan eksperimen tambahan dan tidak boleh dicampurkan dengan hasil E1–E4 yang manifest-nya telah dibekukan.

## 8. Rumusan siap naskah

### Sensitivity analysis

Model performance was sensitive to both the Brix threshold and the data-splitting design. Raising the threshold from 15 to 16 reduced the mean balanced accuracy across models by 0.080 under segment-level splitting and by 0.041 under stalk-level splitting. The effect was not uniform across algorithms, and the best-performing model changed across the four scenarios. Because each scenario used a separately generated fixed split, these differences represent scenario-level sensitivity rather than isolated causal effects of the threshold or grouping strategy. Stalk-level splitting prevented observations from the same stalk from being shared across subsets, but its test set contained only 11 stalks; consequently, its apparently higher balanced accuracy should not be interpreted as evidence that grouped splitting intrinsically improves performance.

### Limitations

This study used 1,863 segment-level observations derived from 104 sugarcane stalks, and measurements from the same stalk were not biologically independent. Although stalk-level splits were included to prevent between-subset leakage, only one fixed split was evaluated per scenario and the grouped test sets contained 11 stalks. The binary outcome was created by thresholding a continuous Brix measurement; 12.24% of observations changed class when the threshold was shifted from 15 to 16, highlighting sensitivity near the decision boundary. The five morphometric predictors did not explicitly capture cultivar, harvest age, season, field conditions, operator, or measurement-device variation. Furthermore, computational benchmarks were obtained in a single CPU environment. External validation across independent sites, seasons, cultivars, and instruments, together with repeated group-aware validation, is therefore needed before broader deployment.

## 9. Keputusan Tahap 9

Tahap 9 dapat dinyatakan selesai sebagai analisis sensitivitas deskriptif dan audit keterbatasan. Klaim utama dipertahankan secara konservatif: tidak ada model yang unggul universal, ambang Brix 16 umumnya lebih menantang, dan kompleksitas deep learning tidak secara konsisten menghasilkan manfaat pada dataset tabular ini. Repeated grouped validation direkomendasikan sebagai penguatan atau penelitian lanjutan, bukan sebagai syarat untuk mengesahkan hasil eksperimen yang sudah selesai.
