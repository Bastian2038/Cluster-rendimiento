# Informe de campaña de inferencia offline de Llama 3.1 70B

Componente del informe definitivo NCCL → 70B.

Matriz `20261130T231608.364712Z-a06a562f` · estado verificado `complete` · marcador publicado `complete`

Modelo y tokenizer fijados a `1605565b47bb9346c5515c34102e054115b4f98b` · BF16 sin cuantización · paralelismo tensorial vLLM/Ray en cuatro y dos nodos.

Índice `SHA-256 30ec05675c92b2749df1021daad399918a6a6a295ed599249d58c93f1672609e` · commit `38080286d15e2a85a01db92c0ac103ab78af0016`.

Huella común de pesos `SHA-256 96655114a2e8dda869140fb9c086fb43346f2bf59d7093ad05540dab475b4db8`.

Duración hasta el índice 29968.0 s · presupuesto 34200 s · retirada confirmada.

## Pares observados

18 de 18 pares verificables. T32 abarca desde la primera admisión hasta la última finalización de las 32 solicitudes medidas. El throughput usa 4096 tokens de salida por lote, `S = T2/T4`, `E = S/2` y `G = 100 × (máx(T2,T4) / mín(T2,T4) − 1)`.

Las ventanas de telemetría se alinean con cotas de reloj antes y después de cada trabajo. El JSON conserva las muestras atribuibles y posibles por fase y nodo. Los tiempos de las fases con cobertura insuficiente siguen disponibles cuando hay otra celda apta en el trabajo. Los logs de NCCL acreditan RoCE en f0. El caudal RDMA y los cuellos de botella requieren mediciones específicas.

La inicialización del motor y las ventanas de calentamiento se registran por separado. Una compilación iniciada en una solicitud forma parte de su ventana. El desglose de compilación por solicitud queda indeterminado.

| Bloque | Entrada | C | T₄ (s) | T₂ (s) | T₂ − T₄ (s) | S | E | G (%) | 4 tokens/s | 2 tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 1 | 709.788 | 1308.365 | 598.578 | 1.843 | 0.922 | 84.332 | 5.771 | 3.131 |
| 1 | 512 | 4 | 207.913 | 373.411 | 165.498 | 1.796 | 0.898 | 79.600 | 19.701 | 10.969 |
| 1 | 512 | 8 | 124.987 | 202.346 | 77.359 | 1.619 | 0.809 | 61.894 | 32.772 | 20.243 |
| 1 | 2048 | 1 | 797.117 | 1376.326 | 579.209 | 1.727 | 0.863 | 72.663 | 5.139 | 2.976 |
| 1 | 2048 | 4 | 298.400 | 443.205 | 144.806 | 1.485 | 0.743 | 48.528 | 13.727 | 9.242 |
| 1 | 2048 | 8 | 214.465 | 268.414 | 53.949 | 1.252 | 0.626 | 25.155 | 19.099 | 15.260 |
| 2 | 512 | 1 | 709.118 | 1265.491 | 556.374 | 1.785 | 0.892 | 78.460 | 5.776 | 3.237 |
| 2 | 512 | 4 | 208.568 | 348.867 | 140.299 | 1.673 | 0.836 | 67.267 | 19.639 | 11.741 |
| 2 | 512 | 8 | 126.158 | 186.865 | 60.707 | 1.481 | 0.741 | 48.119 | 32.467 | 21.920 |
| 2 | 2048 | 1 | 801.396 | 1322.292 | 520.897 | 1.650 | 0.825 | 64.999 | 5.111 | 3.098 |
| 2 | 2048 | 4 | 306.735 | 408.986 | 102.252 | 1.333 | 0.667 | 33.336 | 13.354 | 10.015 |
| 2 | 2048 | 8 | 216.602 | 244.406 | 27.804 | 1.128 | 0.564 | 12.836 | 18.910 | 16.759 |
| 3 | 512 | 1 | 711.977 | 1269.351 | 557.374 | 1.783 | 0.891 | 78.285 | 5.753 | 3.227 |
| 3 | 512 | 4 | 207.853 | 350.913 | 143.060 | 1.688 | 0.844 | 68.828 | 19.706 | 11.672 |
| 3 | 512 | 8 | 124.721 | 188.462 | 63.741 | 1.511 | 0.756 | 51.107 | 32.841 | 21.734 |
| 3 | 2048 | 1 | 800.433 | 1326.171 | 525.738 | 1.657 | 0.828 | 65.682 | 5.117 | 3.089 |
| 3 | 2048 | 4 | 296.507 | 407.816 | 111.309 | 1.375 | 0.688 | 37.540 | 13.814 | 10.044 |
| 3 | 2048 | 8 | 211.512 | 245.537 | 34.025 | 1.161 | 0.580 | 16.087 | 19.365 | 16.682 |

## Brecha por longitud

El criterio requiere `G(C1) − G(C8)` estrictamente positivo en los tres bloques para una brecha menor y estrictamente negativo en los tres para una mayor. La monotonía permite empates. Hay cruce de S=1 cuando se observan pares por encima y por debajo de 1.

### Entrada de 512 tokens

Brecha al pasar de C1 a C8 · menor.

Contraste G(C1) − G(C8) · mediana 27.179 pp · rango [22.438, 30.341] pp en 3 de 3 bloques.

![Brecha y speedup por concurrencia y bloque para 512 tokens](<inferencia-offline-70b-20261130T231608.364712Z-a06a562f-512.svg>)

| Bloque | G(C1) − G(C8) (pp) | Monotonía de G | Ganador C1 / C4 / C8 | Cruce de S=1 |
| ---: | ---: | --- | --- | --- |
| 1 | 22.438 | decreciente | 4 / 4 / 4 | no |
| 2 | 30.341 | decreciente | 4 / 4 / 4 | no |
| 3 | 27.179 | decreciente | 4 / 4 / 4 | no |

### Entrada de 2048 tokens

Brecha al pasar de C1 a C8 · menor.

Contraste G(C1) − G(C8) · mediana 49.595 pp · rango [47.508, 52.162] pp en 3 de 3 bloques.

![Brecha y speedup por concurrencia y bloque para 2048 tokens](<inferencia-offline-70b-20261130T231608.364712Z-a06a562f-2048.svg>)

| Bloque | G(C1) − G(C8) (pp) | Monotonía de G | Ganador C1 / C4 / C8 | Cruce de S=1 |
| ---: | ---: | --- | --- | --- |
| 1 | 47.508 | decreciente | 4 / 4 / 4 | no |
| 2 | 52.162 | decreciente | 4 / 4 / 4 | no |
| 3 | 49.595 | decreciente | 4 / 4 / 4 | no |

## Ejecuciones

| Trabajo | Corrida | Estado | Elegible | Duración bruta (s) |
| --- | --- | --- | --- | ---: |
| `b1-llama31-70b-four` | `20261130T231622.327656Z-8fbb674c` | `complete` | sí | 3792.5 |
| `b1-llama31-70b-pair` | `20261201T001934.845903Z-4e9b015c` | `complete` | sí | 6339.8 |
| `b2-llama31-70b-four` | `20261201T020514.668598Z-2391904d` | `complete` | sí | 3832.1 |
| `b2-llama31-70b-pair` | `20261201T030906.870587Z-3b7165e5` | `complete` | sí | 6074.7 |
| `b3-llama31-70b-four` | `20261201T045021.594544Z-a9ecd6c5` | `complete` | sí | 3828.8 |
| `b3-llama31-70b-pair` | `20261201T055410.437993Z-11d6c578` | `complete` | sí | 6085.5 |
