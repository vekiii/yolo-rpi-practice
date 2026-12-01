# Raspberry Pi: evaluacija na 5000 slika

Svih osam prolaza koristi YOLOv8n, iste COCO val2017 slike istim redosledom, TFLite C++ 2.20.0, XNNPACK i četiri niti. Ulaz je 640×640 uz batch 1, prag pouzdanosti 0,001, NMS IoU 0,7 i najviše 100 detekcija po slici.

## Poređenje modela

| Metrika | FP32 | FP16 težine | INT8, EMA min–max (0,95) | INT8, EMA min–max (0,95), 189 slika po klasi | INT8, globalni min–max | INT8, globalni min–max, 189 slika po klasi | Dinamički INT8 | INT8, globalni min–max, dekodiranje glave u FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mAP50–95 | 0.365712541 | 0.365741991 | 0.281063989 | 0.280016293 | 0.287795150 | 0.283351538 | 0.362365098 | 0.351040135 |
| mAP50 | 0.513711214 | 0.513939253 | 0.454534217 | 0.456046117 | 0.459993896 | 0.454571201 | 0.512821305 | 0.497711909 |
| mAP75 | 0.397511281 | 0.397913689 | 0.308673822 | 0.304985808 | 0.316572124 | 0.309689079 | 0.395935278 | 0.380939021 |
| Učitavanje, ms/slika | 8.137549 | 9.262373 | 9.640214 | 9.243673 | 9.833755 | 9.305463 | 9.253076 | 9.251493 |
| Preprocess, ms/slika | 8.312392 | 8.202460 | 8.246468 | 8.194952 | 8.358723 | 8.285584 | 8.152348 | 8.189110 |
| Inference, ms/slika | 425.772376 | 440.392685 | 210.095403 | 211.496281 | 213.196596 | 214.067449 | 382.009705 | 210.194694 |
| Postprocess, ms/slika | 5.482990 | 5.523155 | 5.443570 | 5.474946 | 5.525058 | 5.560535 | 5.487267 | 5.465463 |
| Ukupno, ms/slika | 447.709495 | 463.385106 | 233.429724 | 234.413728 | 236.918113 | 237.222997 | 404.906291 | 233.104638 |
| Slike/s iz prosečnog ukupnog vremena | 2.23 | 2.16 | 4.28 | 4.27 | 4.22 | 4.22 | 2.47 | 4.29 |

Na istih 5000 slika globalni min–max ima **0,67 procentnih poena viši mAP50–95** od EMA varijante, uz **1,48% duže prosečno vreme inference**. U odnosu na FP32, EMA INT8 ima **50,66% kraće prosečno vreme inference** i **8,46 procentnih poena niži mAP50–95**. Vremena su iz pojedinačnih sačuvanih prolaza.

Dinamički INT8 je u ovom prolazu imao **10,28% kraće prosečno vreme inference** od FP32, uz **0,33 procentna poena niži mAP50–95**.

**Globalni min–max sa dekodiranjem glave u FP32:** model je nastao iz [analize osetljivosti](#drugi-krug-delovi-detekcione-glave), u kojoj je 17 operatora dekodiranja na kraju detekcione glave ostavljeno u FP32, a 63 od 64 konvolucije ostaju statički INT8. mAP50–95 je 0,351040, odnosno **6,32 procentna poena više** od potpuno INT8 globalnog min–max modela i **1,47 procentnih poena niže** od FP32. To je 81,2% gubitka INT8 kvantizacije. Prosečno vreme inference je 210,19 ms: **50,63% kraće od FP32** i 1,41% kraće od potpuno INT8 globalnog min–max modela. U odnosu na dinamički INT8, ima 1,13 procentnih poena niži mAP50–95 i 44,98% kraće vreme inference. mAP50–95 na RPi-ju se od laptop prolaza istog modela (0,351038) razlikuje za 0,000002.

**Novi kalibracioni skup (189 slika po klasi, 14.283 jedinstvene slike):** EMA INT8 postiže mAP50–95 0,280016, što je **0,09 procentnih poena niže** od EMA kalibrisanog na 500 nasumičnih slika (0,281064) i **8,57 procentnih poena niže** od FP32. Prosečno vreme inference je 211,50 ms, odnosno 0,67% više nego kod EMA sa 500 slika. Ovo je jedan prolaz po varijanti, pa razlika u mAP od 0,09 pp ne pokazuje da je neki od dva kalibraciona skupa bolji.

**Globalni min–max sa novim skupom (189 slika po klasi):** mAP50–95 je 0,283352, odnosno **0,44 procentna poena niže** od globalnog min–max kalibrisanog na 500 slika (0,287795), **0,33 procentna poena više** od EMA sa istim novim skupom (0,280016) i **8,24 procentna poena niže** od FP32. Prosečno vreme inference je 214,07 ms: 49,72% kraće od FP32, 0,41% duže od globalnog min–max sa 500 slika i 1,22% duže od EMA sa novim skupom. Kod obe metode je novi skup dao nešto niži mAP50–95 od starog skupa (EMA −0,09 pp, globalni min–max −0,44 pp). Svaka varijanta ima samo jedan prolaz, pa se iz ovoga ne može zaključiti da je jedan skup bolji.

## Dodatne COCO metrike

| Metrika | FP32 | FP16 težine | INT8, EMA min–max (0,95) | INT8, EMA min–max (0,95), 189 slika po klasi | INT8, globalni min–max | INT8, globalni min–max, 189 slika po klasi | Dinamički INT8 | INT8, globalni min–max, dekodiranje glave u FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AP small | 0.173344 | 0.173503 | 0.106638 | 0.109835 | 0.111708 | 0.106282 | 0.174526 | 0.163062 |
| AP medium | 0.403669 | 0.403404 | 0.294872 | 0.299685 | 0.303871 | 0.302844 | 0.399218 | 0.387280 |
| AP large | 0.518428 | 0.518614 | 0.442368 | 0.438796 | 0.438322 | 0.437752 | 0.516434 | 0.497641 |
| AR maxDets=1 | 0.303053 | 0.302694 | 0.254274 | 0.251453 | 0.254534 | 0.251227 | 0.303165 | 0.294563 |
| AR maxDets=10 | 0.492428 | 0.492285 | 0.416631 | 0.418265 | 0.415194 | 0.412478 | 0.491443 | 0.478414 |
| AR maxDets=100 | 0.530585 | 0.530298 | 0.455594 | 0.456711 | 0.452559 | 0.449785 | 0.529373 | 0.515468 |
| AR small | 0.288927 | 0.288991 | 0.227309 | 0.225000 | 0.225156 | 0.212737 | 0.295077 | 0.282928 |
| AR medium | 0.591390 | 0.590679 | 0.503641 | 0.509338 | 0.497058 | 0.501072 | 0.586219 | 0.567780 |
| AR large | 0.703091 | 0.703210 | 0.633530 | 0.635597 | 0.627949 | 0.632106 | 0.707196 | 0.689777 |

## Statistika vremena po slici

Sve vrednosti su u ms, iz 5000 pojedinačnih timing zapisa po modelu. Standardna devijacija je uzoračka (n−1).

| Model | Faza | Mean | Median | Std | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| FP32 | Preprocess | 8.312392 | 8.147996 | 0.531358 | 6.929957 | 10.797741 |
| FP32 | Inference | 425.772376 | 425.561561 | 3.001331 | 420.287201 | 525.867355 |
| FP32 | Postprocess | 5.482990 | 5.452058 | 0.152634 | 5.272367 | 7.219903 |
| FP16 težine | Preprocess | 8.202460 | 8.023194 | 0.557028 | 6.840084 | 14.296861 |
| FP16 težine | Inference | 440.392685 | 440.229800 | 1.744963 | 433.021123 | 462.672541 |
| FP16 težine | Postprocess | 5.523155 | 5.494257 | 0.144905 | 5.318276 | 6.721144 |
| INT8, EMA min–max (0,95) | Preprocess | 8.246468 | 8.087449 | 0.521639 | 6.931173 | 14.314424 |
| INT8, EMA min–max (0,95) | Inference | 210.095403 | 209.903901 | 0.941081 | 208.651681 | 234.099782 |
| INT8, EMA min–max (0,95) | Postprocess | 5.443570 | 5.419756 | 0.115944 | 5.272063 | 6.286271 |
| INT8, EMA (189 slika po klasi) | Preprocess | 8.194952 | 8.034282 | 0.525206 | 6.802643 | 12.840251 |
| INT8, EMA (189 slika po klasi) | Inference | 211.496281 | 211.232154 | 1.280201 | 210.042407 | 254.506857 |
| INT8, EMA (189 slika po klasi) | Postprocess | 5.474946 | 5.452336 | 0.115656 | 5.316128 | 6.405466 |
| INT8, globalni min–max | Preprocess | 8.358723 | 8.187354 | 0.533911 | 6.994361 | 10.661327 |
| INT8, globalni min–max | Inference | 213.196596 | 212.675070 | 5.217607 | 211.876820 | 334.183883 |
| INT8, globalni min–max | Postprocess | 5.525058 | 5.501118 | 0.114690 | 5.355421 | 7.216392 |
| INT8, globalni min–max (189 slika po klasi) | Preprocess | 8.285584 | 8.113765 | 0.533646 | 6.813179 | 12.894620 |
| INT8, globalni min–max (189 slika po klasi) | Inference | 214.067449 | 213.603929 | 1.690537 | 212.504403 | 244.942616 |
| INT8, globalni min–max (189 slika po klasi) | Postprocess | 5.560535 | 5.535669 | 0.111769 | 5.407096 | 7.270813 |
| Dinamički INT8 | Preprocess | 8.152348 | 7.989830 | 0.520300 | 6.805408 | 12.683914 |
| Dinamički INT8 | Inference | 382.009705 | 381.796583 | 3.787483 | 377.199037 | 517.321130 |
| Dinamički INT8 | Postprocess | 5.487267 | 5.458101 | 0.146536 | 5.280479 | 6.535549 |
| INT8, globalni min–max, dekodiranje u FP32 | Preprocess | 8.189110 | 8.012559 | 0.536519 | 6.792084 | 12.897856 |
| INT8, globalni min–max, dekodiranje u FP32 | Inference | 210.194694 | 210.040425 | 0.771303 | 208.843938 | 222.216156 |
| INT8, globalni min–max, dekodiranje u FP32 | Postprocess | 5.465463 | 5.441425 | 0.129256 | 5.277053 | 6.416477 |

## Metodologija i izvori

Preprocess priprema ulazni tenzor, inference meri samo TFLite `Invoke()`, a postprocess uključuje dekodiranje izlaza, filtriranje i NMS. Ukupno vreme uključuje učitavanje slike. Zapisivanje rezultata i COCO evaluacija su van merenja. Timing izveštaji beleže pet internih warmup poziva.

Sve INT8 varijante imaju FP32 ulaz i izlaz. EMA koristi faktor 0,95, a globalni min–max zadržava najmanji minimum i najveći maksimum po tenzoru preko istih 500 kalibracionih slika. Kolone sa 189 slika po klasi koriste [novi kalibracioni skup](../../calibration/README.md) i isti recept, uz EMA ili globalni min–max. Dinamički model koristi INT8 težine i FP32 aktivacije na granicama operacija u grafu, uz izvoz bez kalibracije. Preciznost izvršavanja pojedinačnih kernela nije profilisana. [Statička kalibracija](../guides/tflite_int8.md) · [Dinamički model](../../models/tflite_dynamic_int8/README.md)

- FP32 · [vremena](../../results/eval_5000/rpi_tflite_fp32_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_fp32_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_fp32_5000_predictions.json)
- FP16 težine · [vremena](../../results/eval_5000/rpi_tflite_fp16_weights_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_fp16_weights_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_fp16_weights_5000_predictions.json)
- INT8, EMA min–max (0,95) · [vremena](../../results/eval_5000/rpi_tflite_int8_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_int8_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_int8_5000_predictions.json)
- INT8, globalni min–max · [vremena](../../results/eval_5000/rpi_tflite_int8_global_minmax_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_int8_global_minmax_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_int8_global_minmax_5000_predictions.json)
- INT8, globalni min–max, 189 slika po klasi · [vremena](../../results/eval_5000/rpi_tflite_int8_189_per_class_global_minmax_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_int8_189_per_class_global_minmax_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_int8_189_per_class_global_minmax_5000_predictions.json)
- Dinamički INT8 · [vremena](../../results/eval_5000/rpi_tflite_dynamic_int8_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_dynamic_int8_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_dynamic_int8_5000_predictions.json)
- INT8, EMA min–max (0,95), 189 slika po klasi · [vremena](../../results/eval_5000/rpi_tflite_int8_189_per_class_ema_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_int8_189_per_class_ema_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_int8_189_per_class_ema_5000_predictions.json)
- INT8, globalni min–max, dekodiranje glave u FP32 · [vremena](../../results/eval_5000/rpi_tflite_int8_global_minmax_fp32_head_decode_5000_timing.json) · [COCO metrike](../../results/eval_5000/rpi_tflite_int8_global_minmax_fp32_head_decode_5000_metrics.json) · [predikcije](../../results/eval_5000/rpi_tflite_int8_global_minmax_fp32_head_decode_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_head_decode/inspection.json)

## Osetljivost grupa slojeva na INT8 kvantizaciju (laptop)

Ova analiza traži deo modela u kom statička INT8 kvantizacija gubi najviše tačnosti. Svaki od tri nova modela je ceo YOLOv8n u kom je jedna grupa slojeva ostavljena u FP32 (težine i aktivacije), a ostatak je statički INT8. INT8 deo koristi isti recept i iste kalibracione statistike kao globalni min–max sa 500 slika, bez ponovne kalibracije. Na granicama između FP32 i INT8 delova alat dodaje `QUANTIZE` i `DEQUANTIZE`. Modeli su napravljeni skriptom [quantize_int8_mixed.py](../../tflite_cpp_wrapper/quantize_int8_mixed.py).

| Grupa u FP32 | Operatori u izvornom FP32 grafu | Operatora u FP32 | INT8 konvolucija | Veličina modela, B |
|---|---|---:|---:|---:|
| — (polazni globalni min–max) | — | 0 | 64/64 | 3481104 |
| Backbone (slojevi 0–9) | 0–108 | 109 | 37/64 | 7216208 |
| Neck (slojevi 10–21) | 109–182 | 74 | 46/64 | 6380544 |
| Head (`Detect`, sa DFL i dekodiranjem) | 183–255 | 73 | 45/64 | 6208128 |

Svi prolazi su na laptopu (Windows, TFLite C++ 2.20.0, XNNPACK, četiri niti), na istih 5000 COCO val2017 slika i sa istim podešavanjima kao gore. Polazni globalni min–max je ponovo pokrenut na laptopu, da bi sva poređenja bila na istoj mašini. Na laptopu daje mAP50–95 0,287798, a na RPi-ju 0,287795. FP32 kolona je postojeći laptop prolaz `tflite_fp32_5000`.

| Metrika | FP32 | INT8, globalni min–max | INT8, backbone u FP32 | INT8, neck u FP32 | INT8, head u FP32 |
|---|---:|---:|---:|---:|---:|
| mAP50–95 | 0.365712 | 0.287798 | 0.298349 | 0.288589 | 0.352475 |
| mAP50 | 0.513711 | 0.459944 | 0.475241 | 0.460896 | 0.498334 |
| mAP75 | 0.397511 | 0.316581 | 0.328046 | 0.318122 | 0.382171 |
| AP small | 0.173344 | 0.111745 | 0.117934 | 0.112255 | 0.166138 |
| AP medium | 0.403669 | 0.303876 | 0.317126 | 0.304860 | 0.388476 |
| AP large | 0.518427 | 0.438295 | 0.455263 | 0.440811 | 0.497320 |
| AR maxDets=1 | 0.303053 | 0.254534 | 0.259589 | 0.254553 | 0.295054 |
| AR maxDets=10 | 0.492428 | 0.415215 | 0.426671 | 0.415632 | 0.479888 |
| AR maxDets=100 | 0.530585 | 0.452568 | 0.464024 | 0.453029 | 0.516858 |
| AR small | 0.288927 | 0.225241 | 0.229677 | 0.226521 | 0.284638 |
| AR medium | 0.591390 | 0.497044 | 0.516273 | 0.498576 | 0.572890 |
| AR large | 0.703091 | 0.627949 | 0.644120 | 0.629824 | 0.690465 |
| Učitavanje, ms/slika | 10.410996 | 5.201319 | 7.505959 | 5.624666 | 6.677277 |
| Preprocess, ms/slika | 4.343535 | 3.328077 | 3.458371 | 3.732424 | 3.723895 |
| Inference, ms/slika | 115.516409 | 74.621578 | 86.405762 | 89.684802 | 72.663251 |
| Postprocess, ms/slika | 1.667835 | 0.990487 | 1.069777 | 1.107508 | 1.496363 |
| Ukupno, ms/slika | 131.939457 | 84.141909 | 98.440477 | 100.149946 | 84.561299 |
| Slike/s iz prosečnog ukupnog vremena | 7.58 | 11.88 | 10.16 | 9.99 | 11.83 |

Polazni INT8 model ima 7,79 procentnih poena niži mAP50–95 od FP32. Kada se jedna grupa vrati u FP32, mAP50–95 se popravi za:

| Grupa u FP32 | Porast mAP50–95, pp | Udeo ukupnog gubitka | Preostala razlika do FP32, pp |
|---|---:|---:|---:|
| Backbone | 1,06 | 13,5% | 6,74 |
| Neck | 0,08 | 1,0% | 7,71 |
| Head | 6,47 | 83,0% | 1,32 |

**Najveći deo gubitka tačnosti nastaje u detekcionoj glavi.** Sa glavom u FP32 model vraća 83% gubitka i ostaje 1,32 pp ispod FP32. Backbone u FP32 vraća 1,06 pp, a neck praktično ništa. Udeli se ne moraju sabirati, jer se greške iz različitih grupa mogu pojačavati ili poništavati. Glava je u drugom krugu podeljena na tri dela (videti [ispod](#drugi-krug-delovi-detekcione-glave)).

Statistika vremena po slici, u ms, iz 5000 pojedinačnih timing zapisa po modelu (uzoračka standardna devijacija, n−1):

| Model | Faza | Mean | Median | Std | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| FP32 | Preprocess | 4.343535 | 4.224400 | 1.375500 | 1.897700 | 39.564400 |
| FP32 | Inference | 115.516409 | 113.528300 | 19.704939 | 69.402700 | 336.510400 |
| FP32 | Postprocess | 1.667835 | 1.674600 | 0.549350 | 0.605200 | 18.871200 |
| INT8, globalni min–max | Preprocess | 3.328077 | 3.266850 | 0.347130 | 2.680200 | 9.013100 |
| INT8, globalni min–max | Inference | 74.621578 | 76.146200 | 7.957519 | 60.877400 | 333.856600 |
| INT8, globalni min–max | Postprocess | 0.990487 | 0.974350 | 0.129221 | 0.755500 | 4.620700 |
| INT8, backbone u FP32 | Preprocess | 3.458371 | 3.366800 | 0.619025 | 1.936000 | 17.113000 |
| INT8, backbone u FP32 | Inference | 86.405762 | 84.644600 | 9.444620 | 54.295900 | 236.035200 |
| INT8, backbone u FP32 | Postprocess | 1.069777 | 1.046100 | 0.172579 | 0.463400 | 2.470400 |
| INT8, neck u FP32 | Preprocess | 3.732424 | 3.559050 | 0.935470 | 2.766600 | 42.574500 |
| INT8, neck u FP32 | Inference | 89.684802 | 85.929650 | 14.668333 | 72.578800 | 388.408700 |
| INT8, neck u FP32 | Postprocess | 1.107508 | 1.062350 | 0.251377 | 0.811500 | 9.207000 |
| INT8, head u FP32 | Preprocess | 3.723895 | 3.626850 | 0.419901 | 3.137500 | 10.916100 |
| INT8, head u FP32 | Inference | 72.663251 | 71.264550 | 5.528914 | 67.101200 | 176.713900 |
| INT8, head u FP32 | Postprocess | 1.496363 | 1.455950 | 0.201604 | 1.091600 | 3.845500 |

Laptop vremena nisu pouzdana mera brzine za RPi. Standardne devijacije inference su 5,5–19,7 ms, naspram 0,9–5,2 ms na RPi-ju. FP32 prolaz je iz ranijeg niza (23.11.2026), a četiri INT8 prolaza su od 30.11.2026. Model sa glavom u FP32 je na laptopu imao 1,96 ms kraće prosečno vreme inference od potpuno INT8 modela, iako izvršava više FP32 operacija, što je unutar rasipanja ovih merenja. Brzina mešovitih modela meri se na RPi-ju.

- INT8, globalni min–max (laptop) · [vremena](../../results/eval_5000/tflite_int8_global_minmax_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_5000_predictions.json)
- INT8, backbone u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_backbone_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_backbone_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_backbone_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_backbone/inspection.json)
- INT8, neck u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_neck_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_neck_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_neck_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_neck/inspection.json)
- INT8, head u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_head/inspection.json)
- FP32 (laptop) · [vremena](../../results/eval_5000/tflite_fp32_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_fp32_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_fp32_5000_predictions.json)

### Drugi krug: delovi detekcione glave

Glava je podeljena na tri dela, i za svaki je napravljen model u kom je samo taj deo u FP32. Postupak, kalibracione statistike, mašina i podešavanja su isti kao u prvom krugu.

| Deo glave u FP32 | Operatori u izvornom FP32 grafu | Operatora u FP32 | INT8 konvolucija | Veličina modela, B |
|---|---|---:|---:|---:|
| Grana za kutije (`cv2`, 64 kanala = 4 × 16 DFL binova) | 183–210 | 28 | 55/64 | 4609344 |
| Grana za klase (`cv3`, 80 kanala) | 211–238 | 28 | 55/64 | 5006784 |
| Dekodiranje (DFL softmax i konvolucija, kutije iz rastojanja, množenje sa korakom mreže, sigmoid klasa, normalizacija, završni concat) | 239–255 | 17 | 63/64 | 3556064 |

| Metrika | FP32 | INT8, globalni min–max | INT8, head u FP32 | INT8, grana za kutije u FP32 | INT8, grana za klase u FP32 | INT8, dekodiranje u FP32 |
|---|---:|---:|---:|---:|---:|---:|
| mAP50–95 | 0.365712 | 0.287798 | 0.352475 | 0.287722 | 0.287534 | 0.351038 |
| mAP50 | 0.513711 | 0.459944 | 0.498334 | 0.460271 | 0.459137 | 0.497712 |
| mAP75 | 0.397511 | 0.316581 | 0.382171 | 0.314902 | 0.317108 | 0.380939 |
| AP small | 0.173344 | 0.111745 | 0.166138 | 0.112495 | 0.111942 | 0.163057 |
| AP medium | 0.403669 | 0.303876 | 0.388476 | 0.305209 | 0.304592 | 0.387280 |
| AP large | 0.518427 | 0.438295 | 0.497320 | 0.437984 | 0.436703 | 0.497641 |
| AR maxDets=1 | 0.303053 | 0.254534 | 0.295054 | 0.254683 | 0.256053 | 0.294563 |
| AR maxDets=10 | 0.492428 | 0.415215 | 0.479888 | 0.415178 | 0.416194 | 0.478414 |
| AR maxDets=100 | 0.530585 | 0.452568 | 0.516858 | 0.452179 | 0.453889 | 0.515465 |
| AR small | 0.288927 | 0.225241 | 0.284638 | 0.224736 | 0.228280 | 0.282917 |
| AR medium | 0.591390 | 0.497044 | 0.572890 | 0.497053 | 0.501198 | 0.567780 |
| AR large | 0.703091 | 0.627949 | 0.690465 | 0.629432 | 0.626360 | 0.689777 |
| Učitavanje, ms/slika | 10.410996 | 5.201319 | 6.677277 | 5.919196 | 6.202488 | 6.786400 |
| Preprocess, ms/slika | 4.343535 | 3.328077 | 3.723895 | 3.477989 | 3.578632 | 3.776212 |
| Inference, ms/slika | 115.516409 | 74.621578 | 72.663251 | 84.330908 | 83.181207 | 60.558845 |
| Postprocess, ms/slika | 1.667835 | 0.990487 | 1.496363 | 1.046881 | 1.082618 | 1.464040 |
| Ukupno, ms/slika | 131.939457 | 84.141909 | 84.561299 | 94.775389 | 94.045573 | 72.586082 |
| Slike/s iz prosečnog ukupnog vremena | 7.58 | 11.88 | 11.83 | 10.55 | 10.63 | 13.78 |

| Deo glave u FP32 | Porast mAP50–95, pp | Udeo ukupnog gubitka | Preostala razlika do FP32, pp |
|---|---:|---:|---:|
| Cela glava (prvi krug) | 6,47 | 83,0% | 1,32 |
| Grana za kutije | −0,01 | −0,1% | 7,80 |
| Grana za klase | −0,03 | −0,3% | 7,82 |
| Dekodiranje | 6,32 | 81,2% | 1,47 |

**Gubitak u glavi skoro sav potiče iz dekodiranja.** Kada je samo tih 17 operatora u FP32, a 63 od 64 konvolucije ostanu INT8, model vraća 81,2% ukupnog gubitka i ostaje 1,47 pp ispod FP32. Cela glava u FP32 vraća samo 0,15 pp više. Konvolucione grane za kutije i klase u FP32 ne menjaju mAP50–95 (−0,01 i −0,03 pp).

Kalibrisani opsezi tenzora u dekodiranju se slažu sa ovim rezultatom, ali taj mehanizam nije posebno izmeren. U INT8 jedan tenzor ima 256 nivoa. Spojene koordinate kutija u jedinicama mreže (`Detect_22;26`) imaju opseg od −0,28 do 79,69, pa je korak 0,31 jedinice mreže, odnosno do oko 10 piksela kod koraka mreže 32. Posle množenja sa korakom mreže (`Detect_22;27`, opseg od −8,99 do 651,09) korak je 2,59 piksela, a normalizovane koordinate (`_NormalizeCoords;1`) imaju korak 0,004, oko 2,6 piksela na slici 640×640. Ovakva greška u položaju kutije više pogađa strožiji IoU prag i male objekte. To se vidi i u rezultatima: dekodiranje u FP32 podiže mAP75 za 6,44 pp, mAP50 za 3,78 pp, a AP small za 5,13 pp.

Statistika vremena po slici, u ms, iz 5000 pojedinačnih timing zapisa po modelu (uzoračka standardna devijacija, n−1):

| Model | Faza | Mean | Median | Std | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| INT8, grana za kutije u FP32 | Preprocess | 3.477989 | 3.361000 | 0.666259 | 1.921000 | 27.917600 |
| INT8, grana za kutije u FP32 | Inference | 84.330908 | 82.610650 | 10.678063 | 49.035900 | 455.844800 |
| INT8, grana za kutije u FP32 | Postprocess | 1.046881 | 1.022900 | 0.125449 | 0.464100 | 3.181200 |
| INT8, grana za klase u FP32 | Preprocess | 3.578632 | 3.456950 | 0.570933 | 2.680000 | 13.489600 |
| INT8, grana za klase u FP32 | Inference | 83.181207 | 80.282850 | 8.883982 | 72.199500 | 218.273000 |
| INT8, grana za klase u FP32 | Postprocess | 1.082618 | 1.044400 | 0.171034 | 0.815000 | 3.551800 |
| INT8, dekodiranje u FP32 | Preprocess | 3.776212 | 3.653600 | 0.628958 | 2.994000 | 21.897800 |
| INT8, dekodiranje u FP32 | Inference | 60.558845 | 58.275350 | 7.519746 | 54.150100 | 197.997400 |
| INT8, dekodiranje u FP32 | Postprocess | 1.464040 | 1.419550 | 0.218616 | 1.085300 | 3.770500 |

Ista ograda važi kao za prvi krug: laptop vremena nisu pouzdana mera brzine za RPi. Model sa dekodiranjem u FP32 je na laptopu imao 14,06 ms kraće prosečno vreme inference od potpuno INT8 modela. Jedan mogući razlog je to što FP32 dekodiranje zaobilazi INT8 `SOFTMAX`, koji se na RPi-ju izvršava van XNNPACK-a ([profil](runtime_precision.md#profil-statičkih-int8-modela)), ali to nije provereno na laptopu.

- INT8, grana za kutije u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_box_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_box_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_box_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_head_box/inspection.json)
- INT8, grana za klase u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_cls_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_cls_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_cls_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_head_cls/inspection.json)
- INT8, dekodiranje u FP32 · [vremena](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_decode_5000_timing.json) · [COCO metrike](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_decode_5000_metrics.json) · [predikcije](../../results/eval_5000/tflite_int8_global_minmax_fp32_head_decode_5000_predictions.json) · [model](../../models/tflite_int8_global_minmax_fp32_head_decode/inspection.json)
- Kalibrisani opsezi tenzora · [calibration_qsv.json](../../models/tflite_int8_global_minmax/calibration_qsv.json)
