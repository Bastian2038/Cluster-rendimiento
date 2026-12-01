# Inferencia offline de Llama 3.1 70B en cuatro y dos nodos

Al pasar de 1 a 4 y luego a 8 secuencias simultáneas, la diferencia de tiempo entre cuatro nodos y Pegasus + Octopus disminuyó en los tres bloques. Cuatro nodos completaron antes el lote en los 18 pares. El acercamiento fue mayor con entradas de 2048 tokens. A concurrencia 8, el par tardó una mediana de **16,1 % más** que cuatro nodos con 2048 tokens y **51,1 % más** con 512. [Resultados por bloque](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md).

La matriz `20261130T231608.364712Z-a06a562f` cerró **COMPLETE** el 1 de diciembre de 2026. Se verificaron las seis corridas, **36/36 celdas y 18/18 pares**, sin exclusiones, con 1.152 secuencias medidas y 147.456 tokens de salida. La retirada quedó confirmada. Esta entrega es el informe parcial de 70B. La síntesis definitiva del estudio integrará desde las pruebas NCCL hasta esta inferencia. [Cierre y evidencia](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.json).

## Pregunta y referencia experimental

Para un lote fijo de 32 secuencias que generan 128 tokens cada una, ¿disminuye la brecha de tiempo entre cuatro nodos y Pegasus + Octopus al aumentar la concurrencia de 1 a 8? Se evalúan por separado entradas de 512 y 2048 tokens, con concurrencia 4 como nivel intermedio. [Protocolo de 70B](../inferencia-offline-70b.md).

El estudio contempla cuatro, dos y un nodo. Para 70B, el paralelismo tensorial repartió una réplica entre Pegasus, Octopus, Griffin y Draggon (TP4) y otra entre Pegasus y Octopus (TP2). Pegasus solo quedó excluido antes de la ejecución por una cota calculada. Los 70.553.706.496 parámetros BF16 requieren **131,42 GiB** para los pesos y Pegasus tiene **121,69 GiB de memoria unificada total** para CPU y GPU. Las activaciones, la caché KV y el motor requieren memoria adicional. Por ello solo hay tiempos comparables de cuatro y dos nodos. [Cota y checkpoint](../inferencia-offline-70b.md#antecedente-y-topologías), [inventario](../cluster-cuatro-nodos.md#estado-y-procedencia) y [criterios de comparación](../metodologia-rendimiento.md#b-diseño-comparativo).

El modelo y el tokenizer fueron `meta-llama/Llama-3.1-70B-Instruct`, revisión `1605565b47bb9346c5515c34102e054115b4f98b`, en BF16 sin cuantización. El piloto calificó ambas topologías con 12 celdas válidas, ocho secuencias de calentamiento y dieciséis medidas por celda. Piloto y matriz usaron el commit limpio `38080286d15e2a85a01db92c0ac103ab78af0016` y la misma huella de pesos en los cuatro hosts. [Piloto](piloto-offline-70b-20261130T191402.986486Z-01fba700.md) y [registro de la matriz](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.json).

## Qué representa T32

Pegasus coordinó `AsyncLLM` de vLLM 0.24.0 con Ray 2.48.0. El coordinador admite secuencias pretokenizadas en orden FIFO y repone cada plaza al terminar una secuencia. La concurrencia limita las secuencias en vuelo. Entre topologías se conservaron revisión, precisión, prompts, orden, semilla y longitud de salida. Cada celda principal usó dieciséis secuencias de calentamiento, que se drenaron antes de admitir las 32 medidas. El orden de longitudes y concurrencias varió entre bloques y se conservó dentro de cada par cuatro → dos. [Trabajo y medición](../inferencia-offline-70b.md#trabajo-y-medición) y [configuración](../../experimentos/configs/inferencia-offline-llama31-70b.json).

**T32 abarca desde la primera admisión medida hasta la última finalización, en el reloj monótono de Pegasus.** Incluye planificación, procesamiento de entrada, generación, comunicación y cualquier compilación residual dentro de la ventana. La carga de pesos, la preparación de prompts y el calentamiento preceden al cronómetro. El recorrido es offline, sin cliente HTTP. T32 describe el lote después del calentamiento previsto y no separa por sí solo tiempo de GPU, fases del modelo o comunicación. La tasa de salida es `4096/T32` tokens/s. [Definición y límites de T32](../inferencia-offline-70b.md#trabajo-y-medición).

## Brecha entre cuatro y dos nodos

Para cada bloque, longitud y concurrencia se calcula `S4/2=T2/T4` y `G=100×(máx(T2,T4)/mín(T2,T4)−1)`. Como cuatro nodos ganaron en todos los pares, **G expresa aquí qué porcentaje más tardó Pegasus + Octopus respecto de cuatro nodos**. La tabla presenta la mediana y el rango de los tres valores pareados. Un G menor expresa una brecha relativa menor y el ganador se informa por separado. [Cocientes y tiempos originales](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md#pares-observados).

| Entrada (tokens) | G(C1) (%), mediana [mín.–máx.] | G(C4) (%), mediana [mín.–máx.] | G(C8) (%), mediana [mín.–máx.] | Ganador C1 / C4 / C8 |
| ---: | --- | --- | --- | --- |
| 512 | 78,46 [78,29–84,33] | 68,83 [67,27–79,60] | 51,11 [48,12–61,89] | 4 / 4 / 4 en B1, B2 y B3 |
| 2048 | 65,68 [65,00–72,66] | 37,54 [33,34–48,53] | 16,09 [12,84–25,16] | 4 / 4 / 4 en B1, B2 y B3 |

La diferencia `G(C1)−G(C8)` fue estrictamente positiva en los tres bloques de ambas longitudes. Su mediana fue 27,18 puntos porcentuales con 512 tokens y 49,60 con 2048. C4 confirma que la brecha también disminuyó en el nivel intermedio en cada bloque. No hubo cambios de ganador. Los contrastes siguientes se calcularon dentro de cada bloque antes de obtener su mediana y rango. [Contrastes por longitud](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md#brecha-por-longitud).

| Entrada (tokens) | G1−G8, B1 (pp) | B2 (pp) | B3 (pp) | Mediana [mín.–máx.] (pp) |
| ---: | ---: | ---: | ---: | --- |
| 512 | 22,44 | 30,34 | 27,18 | 27,18 [22,44–30,34] |
| 2048 | 47,51 | 52,16 | 49,60 | 49,60 [47,51–52,16] |

Las figuras conservan cada bloque, la trayectoria de G y el cociente T2/T4. [Entrada de 512 tokens](inferencia-offline-70b-20261130T231608.364712Z-a06a562f-512.svg) y [entrada de 2048 tokens](inferencia-offline-70b-20261130T231608.364712Z-a06a562f-2048.svg).

## Tiempos absolutos y duración de la campaña

La mediana de `T2−T4` se obtiene restando los tiempos **dentro de cada bloque** y tomando después la mediana de esas tres diferencias. Los tiempos de la tabla están en segundos. [Eventos y resúmenes verificados](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.json).

| Entrada / concurrencia | T4 (s), mediana [mín.–máx.] | T2 (s), mediana [mín.–máx.] | T2−T4 (s), mediana [mín.–máx.] |
| --- | --- | --- | --- |
| 512 / C1 | 709,79 [709,12–711,98] | 1269,35 [1265,49–1308,37] | 557,37 [556,37–598,58] |
| 512 / C4 | 207,91 [207,85–208,57] | 350,91 [348,87–373,41] | 143,06 [140,30–165,50] |
| 512 / C8 | 124,99 [124,72–126,16] | 188,46 [186,87–202,35] | 63,74 [60,71–77,36] |
| 2048 / C1 | 800,43 [797,12–801,40] | 1326,17 [1322,29–1376,33] | 525,74 [520,90–579,21] |
| 2048 / C4 | 298,40 [296,51–306,73] | 408,99 [407,82–443,21] | 111,31 [102,25–144,81] |
| 2048 / C8 | 214,46 [211,51–216,60] | 245,54 [244,41–268,41] | 34,03 [27,80–53,95] |

Por ejemplo, con 2048 tokens y C8 en el tercer bloque, cuatro nodos tardaron 211,51 s y el par 245,54 s. El par necesitó 34,03 s adicionales, equivalentes al 16,09 % del tiempo de cuatro nodos. La brecha relativa menor coexistió con una ventaja de cuatro nodos en segundos. [Par del tercer bloque](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md#pares-observados).

La preparación duró **1 h 23 min 57 s**, el piloto **1 h 29 min 4 s** y la matriz **8 h 19 min 28 s**. Estas etapas suman **11 h 12 min 29 s**. Desde el inicio de la preparación el 30 de noviembre hasta el cierre el 1 de diciembre transcurrieron **13 h 47 min 6 s**, incluidos aproximadamente **2 h 34 min 37 s de intervalos entre etapas**. Los intervalos no se atribuyen a cómputo. Las cifras están redondeadas al segundo. [Preparación y calificación](../inferencia-offline-70b.md#calificación-del-30-de-noviembre-de-2026), [duración del piloto](piloto-offline-70b-20261130T191402.986486Z-01fba700.md) y [duración de la matriz](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md).

## Contraste con Llama 8B y alcance

En Llama 3.1 8B también se redujo la brecha de C1 a C8 en los tres bloques de ambas longitudes. Con 512 tokens, las medianas fueron **34,3 %, 42,8 % y 27,7 %** en C1, C4 y C8. Cuatro nodos ganaron en los tres niveles. Con 2048 tokens, las medianas fueron **25,1 %, 10,7 % y 9,4 %**. En el tercer bloque de esa longitud, la brecha creció entre C4 y C8. A 2048/C8, dos nodos terminaron antes en las tres repeticiones de 8B y cuatro nodos en las tres de 70B. El diagnóstico del 21 de noviembre reprodujo el resultado de 8B y midió sus fases y colectivas. [Datos de la serie 4/2/1](inference-20261119T175208.562948Z-e2644646.json), [análisis histórico](inference-20261119-analysis.md#escalabilidad-entre-topologías) y [diagnóstico](inference-20261121-analysis.md).

El contraste con 70B es cualitativo. El T32 histórico provenía del cronómetro del **cliente HTTP**, mientras el actual comienza en la admisión offline al motor. Cambian el modelo y el recorrido de medición. Esta comparación no aísla el efecto del número de parámetros. Los cocientes cuantitativos de esta entrega corresponden a TP4 frente a TP2 de 70B dentro de cada bloque. [Protocolo histórico](../protocolo-inferencia.md) y [protocolo offline](../inferencia-offline-70b.md).

Las pruebas NCCL con f0 habían completado 31 trabajos con corrección numérica y RoCE en los trabajos multinodo. La matriz 70B también acreditó f0/RoCE por participante y cobertura de telemetría sobre las ventanas de carga, con cotas de desfase de reloj. Estos controles documentan la configuración usada. El ancho de banda normalizado de NCCL no predice T32 ni identifica por sí solo un cuello de botella de inferencia. Añadir Griffin y Draggon incorpora diferencias de hardware y driver, y el orden fijo cuatro → dos permite un efecto de orden. Tres bloques describen la variación de esta sesión. El diseño no evalúa calidad de respuesta ni capacidad de serving bajo un SLO. [Resultados NCCL](nccl-20261106-f0-analysis.md), [controles de la matriz](inferencia-offline-70b-20261130T231608.364712Z-a06a562f.json) y [diferencias entre nodos](../cluster-cuatro-nodos.md).
