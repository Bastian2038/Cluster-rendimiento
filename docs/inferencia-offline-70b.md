# Inferencia offline de Llama 3.1 70B en BF16

**Pregunta de investigación.** Al generar 128 tokens por entrada para un lote fijo de 32 secuencias, ¿se reduce la brecha de tiempo entre cuatro nodos y Pegasus + Octopus al subir la concurrencia de 1 a 8? ¿Cambia la respuesta con entradas de 512 y 2048 tokens? Este protocolo define las condiciones de medida. El informe de esta campaña es una entrega parcial del estudio que integra desde las pruebas NCCL hasta esta última inferencia. [Hoja de ruta](hoja-de-ruta.md#entregas-pendientes).

## Antecedente y topologías

En Llama 3.1 8B, a 512 tokens la brecha relativa mediana fue 34,3 %, 42,8 % y 27,7 % en concurrencias 1, 4 y 8. Ganaron cuatro nodos en las tres. A 2048 tokens fue 25,1 %, 10,7 % y 9,4 % y en el último nivel ganaron dos. El cronómetro histórico pertenecía al cliente HTTP. Ese antecedente motiva contrastar la forma de la curva dentro de la nueva campaña offline. [Cocientes pareados del 19 de noviembre](resultados/inference-20261119-analysis.md#escalabilidad-entre-topologías).

Se usa el checkpoint original `meta-llama/Llama-3.1-70B-Instruct` y su tokenizer en `1605565b47bb9346c5515c34102e054115b4f98b`. Una réplica con paralelismo tensorial de grado 4 reúne Pegasus, Octopus, Griffin y Draggon. El grado 2 reúne Pegasus y Octopus. El inventario registró **121,69 GiB de memoria unificada** en Pegasus. Los 70.553.706.496 parámetros BF16 ocupan **141.107.412.992 bytes (131,42 GiB)** antes de activaciones, caché KV y motor. Para Pegasus solo se documenta una exclusión por cota calculada de memoria residente. Los speedups 2/1 y 4/1 quedan sin estimar. [Metadatos de Meta](https://huggingface.co/api/models/meta-llama/Llama-3.1-70B-Instruct) e [inventario](cluster-cuatro-nodos.md#estado-y-procedencia).

## Calificación del 30 de noviembre de 2026

La preparación y verificación de los pesos en los cuatro nodos duró **1 h 23 min 57 s**. Los 30 archivos de pesos y los seis archivos auxiliares produjeron la misma huella en todos los hosts. El piloto terminó a las **20:43:06 UTC** con las 12 celdas válidas, 24.576 tokens de salida medidos y retirada confirmada. La proyección de matriz derivada del piloto es **8 h 24 min 57 s**. [Informe del piloto](resultados/piloto-offline-70b-20261130T191402.986486Z-01fba700.md) y [evidencia por corrida y celda](resultados/piloto-offline-70b-20261130T191402.986486Z-01fba700.json).

El preparador de 70B usó los destinos SSH del inventario. La copia a Griffin y Draggon salió por la interfaz de gestión de 1 Gb/s. En la preparación de Qwen 9B y Llama 8B del 6 de noviembre, las copias a los tres nodos remotos usaron las direcciones de f0. En el piloto 70B, las GPU de ambas topologías acreditaron comunicación NCCL por f0 con RoCE. La distribución de los archivos finalizó antes de la inferencia. [Inventario de red](cluster-cuatro-nodos.md#red-y-switch-observados), [distribución histórica](resultados/inference-distribucion-20261106.json) y [cierre 70B](resultados/piloto-offline-70b-20261130T191402.986486Z-01fba700.json).

## Cierre de matriz del 1 de diciembre de 2026

La matriz terminó a las **04:35:36 de Santiago** tras **8 h 19 min 28 s**, dentro del límite de 9 h 30 min. Las seis corridas completaron 576 secuencias de calentamiento y 1.152 medidas. Cuatro nodos terminaron antes en las 18 comparaciones. Al pasar de una a ocho secuencias simultáneas, la brecha cayó en los tres bloques con ambas longitudes de entrada. La reducción mediana fue de 27,2 puntos porcentuales con 512 tokens y de 49,6 con 2048. [Interpretación y contraste con Llama 8B](resultados/inferencia-offline-70b-20261130-analisis.md), [mediciones y figuras](resultados/inferencia-offline-70b-20261130T231608.364712Z-a06a562f.md) y [evidencia por bloque](resultados/inferencia-offline-70b-20261130T231608.364712Z-a06a562f.json).

## Trabajo y medición

El coordinador de Pegasus usa `AsyncLLM` de vLLM 0.24.0 con Ray 2.48.0 y la imagen ARM64 fijada por digest. Alimenta secuencias pretokenizadas en orden FIFO y repone cada plaza al completarse una secuencia. Se fija temperatura 0, semilla 20261106 y terminación en 128 tokens. Los límites del motor son 8 secuencias y 4096 tokens por iteración, contexto máximo 4096 y procesamiento de entrada por fragmentos. Cada etapa reutiliza los mismos identificadores y su orden para ambas topologías. La ejecución usa la red f0 y paralelismo de pipeline y de datos de grado 1. [Configuración versionada](../experimentos/configs/inferencia-offline-llama31-70b.json) y [ejemplo de inferencia directa de vLLM](https://github.com/vllm-project/vllm/blob/v0.24.0/examples/deployment/async_llm_streaming.py).

| Etapa | Orden por bloque | Celdas | Secuencias por celda, calentamiento + medida | Total medido |
| --- | --- | ---: | ---: | ---: |
| Piloto | 4 → 2, una vez | 12 | 8 + 16 | 192 |
| Matriz | 4 → 2, tres veces | 36 | 16 + 32 | 1.152 |

En cada grupo se prueban las dos longitudes con las tres concurrencias. El primer bloque recorre 1/4/8, el segundo 4/8/1 y el tercero 8/1/4. Se abre con 2048 tokens en el segundo bloque y con 512 en los otros dos. Dentro de cada bloque se conserva el mismo orden en ambos grupos. El piloto tiene una sesión de hasta 7200 s con 300 s reservados al cierre. Para iniciar la matriz se necesitan ambos grupos calificados en un cierre de piloto y un límite explícito de tiempo de pared. Un piloto incompleto conserva la evidencia de viabilidad alcanzada.

T32 abarca desde la primera admisión medida hasta la última finalización en el reloj monótono de Pegasus. El calentamiento se drena antes de comenzar la medición. Se informan segundos por lote, `4096/T32` tokens de salida/s y `T2−T4` en segundos. Para trabajo idéntico del mismo bloque, `S=T2/T4` identifica al ganador y `S/2` mide su eficiencia relativa. La brecha porcentual es `G=100×(max(T2,T4)/min(T2,T4)−1)`. Por longitud se calcula `G(1)−G(8)` para cada uno de los tres bloques. Tres diferencias estrictamente positivas sustentan una reducción consistente. Se publican las diferencias individuales, mediana, rango, trayectoria por C4 y cambios de ganador. Los signos discrepantes se clasifican como mixtos y la falta de pares deja la tendencia incompleta. El informe conserva una figura por longitud. [Metodología de comparación](metodologia-rendimiento.md#b-diseño-comparativo).

Para cada celda se comprueban los identificadores de las secuencias y sus 128 tokens de salida. La telemetría identifica la GPU de cada rank y cubre la ventana medida. Dos lecturas del reloj de cada nodo, una antes y otra después de la corrida, permiten acotar su desfase respecto de Pegasus. Los registros de NCCL y el tipo de enlace de las interfaces identifican el transporte usado. T32 representa el lote después de las 16 secuencias de calentamiento previstas. Una compilación residual dentro de la ventana cuenta en T32, de modo que la interpretación se limita a ese calentamiento. El orden fijo cuatro → dos deja abierto un efecto de orden. Con tres bloques, la mediana y el rango describen la variabilidad observada.

## Revisión, ejecución y publicación

La planificación local enumera participantes, comandos de Ray y del motor, y recuentos. El preflight local comprueba la ruta del snapshot. Los siguientes comandos se ejecutan desde la raíz.

```bash
python3 -B -m infraestructura.inference_offline plan --stage pilot
python3 -B -m infraestructura.inference_offline plan --stage matrix
python3 -B -m infraestructura.inference_offline_assets plan
python3 -B -m infraestructura.inference_offline preflight
```

Antes del piloto, verificar el SHA de partida en `origin/main`, revisar el diff y las pruebas CPU y hacer commit y push del protocolo, el código y su configuración. Cada ejecución conservará el commit limpio. Presentar para autorización la descarga, espacio, comandos, nodos, ventana y salidas previstas. La preparación obtiene la revisión fijada una vez, distribuye el snapshot y verifica su contenido en los cuatro nodos. Los pesos y sus recibos permanecen en la caché local. El preflight operativo comprueba participantes, imagen, disponibilidad y recibos antes de reservar GPU.

```bash
python3 -B -m infraestructura.inference_offline_assets prepare --execute --deadline-seconds 10800
python3 -B -m infraestructura.inference_offline preflight --live
python3 -B -m infraestructura.inference_offline pilot --execute --session-limit-seconds 7200
```

El ejecutor imprime el directorio de cierre. Usar su ruta como `pilot_dir`. El plan de matriz lee el cierre para publicar la calificación y el tiempo proyectado. Para un bloque suma la sobrecarga de los dos trabajos del piloto, el calentamiento de 8 secuencias y 2,5 veces la medición de 16 secuencias de cada celda. Ese factor representa 8 secuencias adicionales de calentamiento y 32 medidas a la tasa observada. La proyección multiplica el bloque por tres y agrega una sola vez la preparación global y los 300 s de reserva de cierre. La autorización de matriz fija `limite_matriz_s`. Guardar el primer derivado en `resultados/tmp` permite usar el mismo commit limpio en ambas etapas. Usar rutas de salida nuevas.

```bash
python3 -B -m infraestructura.inference_offline report "$pilot_dir" --output "resultados/tmp/piloto-offline-70b-${pilot_dir##*/}"
python3 -B -m infraestructura.inference_offline plan --stage matrix --pilot-dir "$pilot_dir"
python3 -B -m infraestructura.inference_offline run --execute --pilot-dir "$pilot_dir" --session-limit-seconds "$limite_matriz_s"
python3 -B -m infraestructura.inference_offline report "$pilot_dir" --output "docs/resultados/piloto-offline-70b-${pilot_dir##*/}"
python3 -B -m infraestructura.inference_offline report "$matriz_dir" --output "docs/resultados/inferencia-offline-70b-${matriz_dir##*/}"
```

Archivar por corrida las huellas del código, configuración, revisión y pesos, los lotes y los eventos por secuencia, versiones efectivas, host, UUID y rank observados, transporte multinodo, logs, telemetría y constancia de retirada. Por compatibilidad con los manifiestos de inferencia se conserva `kind=inference-serving` y el protocolo identifica explícitamente la ejecución offline. Publicar los derivados verificados en el índice de resultados y enlazarlos desde la hoja de ruta mediante un segundo commit y push. Conservar los SHA remotos del código de ejecución y de la publicación. [Ciclo de vida de la evidencia](reproducibilidad.md#ciclo-de-vida).

El presupuesto inicial fue de 3–6 h de implementación, pruebas y auditoría, 1–3 h de adquisición y distribución, 1–2 h de piloto, 6–12 h de matriz y 1–3 h de análisis y publicación. La preparación de pesos, el piloto y la matriz sumaron **11 h 12 min 29 s** de ejecución. Desde el comienzo de la preparación hasta el cierre de la matriz transcurrieron **13 h 47 min 6 s**, incluidos los intervalos entre etapas. Para redactar y revisar el informe definitivo se habían presupuestado 8–16 h adicionales.

## Opciones futuras para un nodo

| Alternativa | Pregunta y condición de comparación |
| --- | --- |
| Pegasus con checkpoint FP8 o INT4 | ¿Cómo escala 70B entre cuatro, dos y un nodo con esa precisión? Validar el kernel en GB10 y repetir las tres topologías con el mismo checkpoint, tokenizer y configuración. [FP8](https://huggingface.co/RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8) y [AWQ INT4](https://huggingface.co/hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4/tree/2123003760781134cfc31124aa6560a45b491fdf). |
| Pegasus con BF16 y lectura de capas desde NVMe | ¿Qué tiempo cuesta completar el lote conservando la precisión? Calificar un motor con descarga a disco y medir E/S junto al tiempo de inferencia en una serie propia. [Carga desde disco](https://huggingface.co/docs/accelerate/en/package_reference/big_modeling#accelerate.disk_offload). |
| Un nodo con mayor memoria | ¿Qué rendimiento se obtiene manteniendo en memoria pesos BF16, caché KV y motor? Identificar el equipo como una referencia de hardware distinta de Pegasus. |
