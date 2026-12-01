# Preciznost izvršavanja na Raspberry Pi 4

Dokument beleži kojom preciznošću se modeli stvarno izvršavaju na RPi 4, a ne samo kako su sačuvani u `.tflite` fajlu. Izvori su izvorni kod TFLite 2.20.0 koji koristi build, profil operatora iz alata `benchmark_model` i provera procesora na samom uređaju.

## Okruženje

- Raspberry Pi 4, Cortex-A72, 32-bitni `armhf` korisnički prostor, 64-bitni kernel.
- Wrapper i `benchmark_model` su prevedeni sa `-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard` ([RPi build](../guides/rpi_tflite_build.md)).
- TFLite C++ 2.20.0, XNNPACK delegat, četiri niti.
- Wrapper koristi `TfLiteXNNPackDelegateOptionsDefault()` i ne uključuje `FORCE_FP16` ([main.cpp](../../tflite_cpp_wrapper/main.cpp)). TFLite CMake ne definiše `XNNPACK_DELEGATE_FORCE_PRECISION_FP16`.
- TFLite CMake definiše `XNNPACK_DELEGATE_ENABLE_QS8`, `XNNPACK_DELEGATE_ENABLE_QU8` i `XNNPACK_DELEGATE_USE_LATEST_OPS`. Poslednja definicija omogućava XNNPACK-u da preuzme konvolucije sa FP32 ulazom i INT8 težinama (dinamička kvantizacija).

## FP16 aritmetika na procesoru

| Provera na RPi 4 | Rezultat |
|---|---|
| `grep -m1 -i features /proc/cpuinfo` | `fp asimd evtstrm crc32 cpuid`; nema `fphp` ni `asimdhp` |
| `gcc -mcpu=cortex-a72 -dM -E -` | nijedan FP16 makro |
| `gcc -march=armv8.2-a+fp16 -mfpu=neon-fp-armv8 -mfloat-abi=hard -dM -E -` | `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC 1`, `__ARM_FEATURE_FP16_SCALAR_ARITHMETIC 1` |

Prema ACLE specifikaciji ([ARM-software/acle](https://github.com/ARM-software/acle)), `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` je definisan kada hardver podržava 16-bitne floating-point aritmetičke instrukcije. Te instrukcije uvodi Armv8.2-A. U tabeli Neon intrinsika:

| Intrinsic | Instrukcija | Arhitekture u ACLE | Sekcija |
|---|---|---|---|
| `vcvt_f32_f16` | `FCVTL` | `v7/A32/A64` | Data type conversion |
| `vcvt_f16_f32` | `FCVTN` | `v7/A32/A64` | Data type conversion |
| `vaddq_f16` | `FADD Vd.8H` | `A32/A64` | fp16 vector intrinsics (from ARMv8.2-A) |
| `vmulq_f16` | `FMUL Vd.8H` | `A32/A64` | fp16 vector intrinsics (from ARMv8.2-A) |
| `vfmaq_f16` | `FMLA Vd.8H` | `A32/A64` | fp16 vector intrinsics (from ARMv8.2-A) |

RPi 4 ima konverziju između FP16 i FP32, ali nema FP16 aritmetiku. Nijedan test u projektu nije računao u 16 bita.

## Preciznost po modelu

| Model | Težine u fajlu | Aktivacije između operacija | Računanje konvolucija |
|---|---|---|---|
| FP32 | FP32 | FP32 | FP32 |
| FP16 težine | FP16, preko `DEQUANTIZE` u FP32 | FP32 | FP32 |
| Statički INT8 (EMA i globalni min–max, oba kalibraciona skupa) | INT8 po kanalu, INT32 bias | INT8, osim FP32 ulaza i izlaza modela | INT8 × INT8, INT32 akumulacija, requantizacija u INT8 |
| Dinamički INT8 | INT8 po kanalu | FP32 | Ulaz se kvantizuje u INT8 u toku rada; INT8 × INT8, INT32 akumulacija, izlaz FP32 |
| Statički INT8, dekodiranje glave u FP32 | INT8 po kanalu, osim FP32 DFL konvolucije | INT8 do dekodiranja; FP32 u 17 operatora dekodiranja | 63 konvolucije kao statički INT8; DFL konvolucija u FP32 |

Kod statičkog INT8, skale i zero pointi aktivacija su fiksirani u modelu i potiču iz kalibracije. Kod dinamičkog INT8, skala ulaza svake konvolucije se računa u toku rada iz trenutne aktivacije. INT32 akumulator postoji samo unutar operacije.

## Profil dinamičkog INT8 modela

Komanda na RPi-ju (nasumičan ulaz, 5 zagrevanja, 50 merenja):

```bash
"$B" --graph=models/tflite_dynamic_int8/yolov8n_dynamic_int8.tflite \
  --num_threads=4 --use_xnnpack=true --enable_op_profiling=true \
  --warmup_runs=5 --num_runs=50
```

Prosek je 377,5 ms po prolazu. Single-image benchmark istog modela imao je 378,7 ms inference.

| XNNPACK operator | Čvorova | Poziva | Udeo vremena |
|---|---:|---:|---:|
| `Convolution (NHWC, QD8, F32, QC8W) IGEMM` | 32 | 39 | 38,17% |
| `Sigmoid (NC)` | 49 | 58 | 12,87% |
| `Fully Connected (NC, QD8, F32, QC8W) GEMM` | 23 | 25 | 11,87% |
| `Multiply (ND)` | 51 | 60 | 11,16% |
| `Copy (NC, X32)` | 15 | 17 | 7,27% |
| `Convert (NC, F32, QD8)` | 32 | 39 | 6,44% |
| `Constant Pad (ND, X32)` | 7 | 7 | 5,59% |
| `Slice (ND, X32)` | 16 | 18 | 2,35% |
| `Transpose (ND, X32)` | 8 | 8 | 2,28% |
| `Add (ND)` | 8 | 8 | 0,89% |
| `Softmax (NC, F32)` | 1 | 1 | 0,48% |
| `RESIZE_NEAREST_NEIGHBOR` (van delegata) | 2 | 2 | 0,45% |
| `Max Pooling (NHWC, F32)` | 3 | 3 | 0,15% |
| `Static Reshape`, `Subtract` | 10 | 10 | 0,03% |

- Svih 64 konvolucija modela izvršava XNNPACK kao dinamički kvantizovane: 39 poziva `Convolution` i 25 poziva `Fully Connected`, koji izvršava 1×1 konvolucije. Nijedna konvolucija ne radi u FP32.
- Oznake: `QD8` je dinamički kvantizovan INT8 ulaz, `QC8W` su INT8 težine sa skalom po kanalu, `F32` je izlaz.
- XNNPACK je preuzeo graf u tri dela. Dva `RESIZE_NEAREST_NEIGHBOR` operatora (upsample u neck-u) izvršava ugrađeni TFLite kernel.
- Oko 24% vremena troše `Sigmoid` i `Multiply` (SiLU), a oko 17,5% kopiranje, padding, slice i transpose. Ti operatori rade nad FP32 aktivacijama. Konverzija aktivacija u INT8 troši 6,4%.

Izvor: `results/profiles/rpi_profile_dynamic_int8.txt` i `results/profiles/rpi_fp16_check.txt` (lokalno, `results/` nije pod verzionisanjem).

## Profil statičkih INT8 modela

Ista komanda, za sva četiri statička modela. Izvori su `results/profiles/rpi_profile_<model>.txt`.

| Model | Prosek, ms | XNNPACK delova | Poziva `Convert (NC)` |
|---|---:|---:|---:|
| `tflite_int8` (EMA, 500 slika) | 213,85 | 4 | 32 |
| `tflite_int8_global_minmax` (500 slika) | 210,45 | 4 | 23 |
| `tflite_int8_189_per_class_ema` | 211,63 | 4 | 32 |
| `tflite_int8_189_per_class_global_minmax` | 211,78 | 4 | 29 |

Raspodela vremena je ista kod sva četiri modela, uz razlike do 0,3 procentna poena. Primer za EMA sa 500 slika:

| Operator | Poziva | Udeo vremena |
|---|---:|---:|
| `Convolution (NHWC, QC8) IGEMM` | 39 | 67,91% |
| `Fully Connected (NC, QS8, QC8W) GEMM` (1×1 konvolucije) | 24 | 15,71% |
| `SOFTMAX` (DFL u glavi, van delegata) | 1 | 4,63% |
| `Copy (NC, X8)` (concat) | 17 | 3,31% |
| `Invalid Unary Op` | 58 | 2,90% |
| `Convert (NC)` (`QUANTIZE`/`DEQUANTIZE`) | 32 | 2,62% |
| `Slice (ND, X8)` | 18 | 1,21% |
| `Transpose (ND, X8)` | 8 | 0,95% |
| `RESIZE_NEAREST_NEIGHBOR` (van delegata) | 2 | 0,24% |
| `Add (ND)` | 8 | 0,22% |
| `Fully Connected (NC, QS8) GEMM` | 1 | 0,19% |
| `Max Pooling (NHWC, S8)`, `Multiply`, `Subtract`, `Static Reshape` | 16 | 0,14% |

- Svih 64 konvolucija radi INT8 × INT8 u XNNPACK-u: 39 `Convolution`, 24 `Fully Connected` sa skalom težina po kanalu (`QC8W`) i jedna `Fully Connected (NC, QS8)` sa jednom skalom težina. To odgovara pregledu grafa, gde 63 konvolucije imaju više skala težina, a jedna jednu.
- Konvolucije troše oko 83,6% vremena. Kod dinamičkog INT8 one troše oko 50%, a ostatak odlazi na FP32 elementwise operacije, kopiranje i konverzije.
- `PAD` operatori (7 u grafu) se ne pojavljuju u profilu statičkog modela. Kod dinamičkog modela troše 5,6% vremena. Verovatno su spojeni sa konvolucijom, ali to nije posebno provereno.
- Graf ima 58 `LOGISTIC` i 60 `MUL` operatora. U profilu je 58 poziva operatora koji profiler naziva `Invalid Unary Op` i samo 3 poziva `Multiply`. Verovatno je XNNPACK spojio SiLU (`x · sigmoid(x)`) u jednu INT8 unarnu operaciju čiji naziv profiler ne prepoznaje, ali to nije potvrđeno u izvornom kodu.
- `SOFTMAX` iz DFL dela detekcione glave izvršava ugrađeni TFLite kernel nad INT8 podacima, uz 9,9 ms po prolazu. Kod dinamičkog modela isti softmax radi XNNPACK u FP32 za 1,8 ms.
- Broj poziva `Convert (NC)` prati broj `QUANTIZE` requantizacija u grafu: 32 kod oba EMA modela, 29 kod globalnog min–max sa 189 slika po klasi, 23 kod globalnog min–max sa 500 slika.
- Razlike u prosečnom vremenu između četiri statička modela su do 3,4 ms (1,6%), iz po jednog profila sa 50 prolaza na nasumičnom ulazu.

## Profil INT8 modela sa dekodiranjem glave u FP32

Model `tflite_int8_global_minmax_fp32_head_decode` je globalni min–max INT8 model (500 slika) u kom je 17 operatora dekodiranja na kraju detekcione glave ostavljeno u FP32: DFL softmax i konvolucija, pretvaranje rastojanja u kutije, množenje sa korakom mreže, sigmoid klasa, normalizacija i završni concat ([analiza osetljivosti](results.md#drugi-krug-delovi-detekcione-glave)). Profil je napravljen istom komandom kao gore. Izvor je `results/profiles/rpi_profile_tflite_int8_global_minmax_fp32_head_decode.txt`.

| Model | Prosek, ms | XNNPACK delova | `SOFTMAX` |
|---|---:|---:|---|
| `tflite_int8_global_minmax` | 210,45 | 4 | INT8, ugrađeni TFLite kernel van delegata, 9,86 ms |
| `tflite_int8_global_minmax_fp32_head_decode` | 208,69 | 3 | FP32, XNNPACK `Softmax (NC, F32)`, 1,78 ms |

| Operator | Poziva | Prosek, ms | Udeo vremena |
|---|---:|---:|---:|
| `Convolution (NHWC, QC8) IGEMM` | 39 | 143,01 | 68,73% |
| `Fully Connected (NC, QS8, QC8W) GEMM` (1×1 konvolucije) | 24 | 33,43 | 16,07% |
| `Copy (NC, X8)` (concat) | 15 | 7,03 | 3,38% |
| `Invalid Unary Op` | 57 | 5,68 | 2,73% |
| `Convert (NC)` (`QUANTIZE`/`DEQUANTIZE`) | 24 | 5,58 | 2,68% |
| `Slice (ND, X8)` | 16 | 2,67 | 1,28% |
| `Copy (NC, X32)` | 2 | 1,81 | 0,87% |
| `Softmax (NC, F32)` | 1 | 1,78 | 0,85% |
| `Sigmoid (NC)` | 1 | 1,55 | 0,75% |
| `Transpose (ND, X8)` | 7 | 1,47 | 0,71% |
| `Transpose (ND, X32)` | 1 | 1,45 | 0,70% |
| `Fully Connected (NC, F32) GEMM` (DFL konvolucija) | 1 | 0,99 | 0,48% |
| `RESIZE_NEAREST_NEIGHBOR` (van delegata) | 2 | 0,54 | 0,26% |
| `Add (ND)`, `Multiply (ND)`, `Max Pooling (NHWC, S8)`, `Subtract (ND)`, `Static Reshape (NC)`, `Slice (ND, X32)` | 26 | 1,08 | 0,52% |

- Konvolucije troše 84,8% vremena, kao kod potpuno INT8 modela. Od 64 konvolucije, 63 rade INT8 × INT8, a DFL konvolucija radi u FP32 (`Fully Connected (NC, F32)`).
- FP32 operatori dekodiranja (`X32` kopiranje, slice i transpose, `Softmax`, `Sigmoid`, FP32 `Fully Connected`) zajedno troše oko 7,6 ms. U tome nisu sabiranja, oduzimanja i množenja iz dekodiranja, jer ih profil ne odvaja od istih INT8 operatora. Potpuno INT8 model samo za INT8 `SOFTMAX` troši 9,86 ms.
- Pošto INT8 `SOFTMAX` više ne izvršava ugrađeni kernel van delegata, XNNPACK preuzima graf u tri dela umesto četiri. Van delegata ostaju samo dva `RESIZE_NEAREST_NEIGHBOR` operatora.
- Prosek profila je 1,76 ms (0,84%) kraći od potpuno INT8 globalnog min–max modela. Iz po jednog profila sa 50 prolaza to je u redu veličine razlika između statičkih INT8 modela.
