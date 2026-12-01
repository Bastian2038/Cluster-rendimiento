# Hoja de ruta del estudio de rendimiento

La campaña de capacidad de serving cerró el 22 de noviembre con 18 corridas, 126 puntos verificados y 16.128 solicitudes medidas. [Capacidad de serving](capacidad-serving.md).

El piloto v2 de SFT de Llama calificó los grupos de cuatro, dos y un nodo el 23 de noviembre de 2026. Los dos intentos v1 habían cerrado como parciales en la ventana original, que venció a las 02:58:24 UTC del mismo día. [Cierre del piloto v2](resultados/sft-piloto-20261123T124235.848078Z-2b3e57de.md) e [histórico de v1](resultados/README.md#segundo-intento-del-piloto-sft).

La matriz de rendimiento de SFT cerró el mismo día en **45 min 55 s**, con las nueve corridas y los tres pares comparables en cada bloque. [Cierre de la matriz](resultados/sft-matriz-20261123T145848.085415Z-0ea5e3a5.md).

El piloto del 30 de noviembre calificó la inferencia offline de Llama 3.1 70B en BF16 en cuatro y dos nodos. El 1 de diciembre la matriz cerró en **8 h 19 min 28 s** con las 36 celdas válidas. Las mediciones de todas las campañas previstas para el informe definitivo ya están disponibles. [Piloto de 70B](resultados/piloto-offline-70b-20261130T191402.986486Z-01fba700.md) e [informe parcial de 70B](resultados/inferencia-offline-70b-20261130-analisis.md).

## Evidencia que ya se puede usar

| Pregunta | Estado y evidencia |
| --- | --- |
| ¿Qué equipos participan y cómo se comunican? | El inventario identificó tres DGX Spark y un ASUS GX10. La matriz NCCL por las interfaces f0 completó las 31 pruebas de cuatro, dos y un nodo. [Inventario](cluster-cuatro-nodos.md) y [resultados NCCL](resultados/nccl-20261106-f0-analysis.md). |
| ¿Cuál es la referencia de un nodo? | Pegasus se midió en los tres bloques contemporáneos del 19 de noviembre junto a Pegasus + Octopus y el grupo de cuatro. Se validaron 108 celdas de los dos modelos. [Comparación 4/2/1](resultados/inference-20261119-analysis.md). |
| ¿Por qué dos nodos terminaron antes con entradas de 2048 tokens y concurrencia 8? | El 21 de noviembre el diagnóstico localizó el mayor incremento de tiempo en el procesamiento previo al primer token. Las 36 trazas muestran más tiempo en comunicación colectiva en los pasos que mezclaron entrada y generación. Cuatro nodos ganaron en las dos cargas de control. [Mediciones, interpretación y límites](resultados/inference-20261121-analysis.md). |
| ¿Qué tasa de serving cumplió el objetivo en los tres bloques? | Cuatro y dos nodos alcanzaron 1,00 solicitudes/s con Qwen y 1,25 con Llama. Pegasus alcanzó 0,50 con ambos. El primer incumplimiento quedó 0,25 solicitudes/s por encima en cada caso. [Fronteras observadas](capacidad-serving.md#cierre-del-22-de-noviembre-de-2026). |
| ¿Qué verificó el piloto SFT? | Cada topología acreditó gradientes y cambios de pesos en los 291 tensores y reprodujo las pérdidas de los pasos 3 y 4 al restaurar el checkpoint. [Evidencia de calificación](resultados/README.md#piloto-v2-de-sft-completo). |
| ¿Qué configuración entrenó más rápido y cuál usó menos memoria por GPU? | Pegasus + Octopus tardaron una mediana de 135,35 s por 40.960 tokens procesados, Pegasus solo 177,00 s y cuatro nodos 337,71 s. El pico CUDA asignado por GPU fue de 49,79, 64,76 y 20,85 GiB, respectivamente. [Resultados de SFT de Llama](resultados/sft-matriz-20261123T145848.085415Z-0ea5e3a5.md). |
| ¿Se reduce la diferencia entre cuatro y dos nodos al atender más secuencias simultáneas con Llama 70B? | En los tres bloques, la brecha bajó tanto de 1 a 4 como de 4 a 8 secuencias simultáneas. Cuatro nodos terminaron antes en los 18 pares. La reducción mediana entre 1 y 8 fue de 27,2 puntos porcentuales con entradas de 512 tokens y de 49,6 con 2048. Los pesos BF16 exceden la memoria de Pegasus solo. [Análisis de inferencia offline](resultados/inferencia-offline-70b-20261130-analisis.md). |

## Entregas pendientes

Queda redactar y revisar el **informe definitivo**. El informe parcial de 70B cierra la última medición prevista. La síntesis puede empezar con las evidencias de la tabla anterior. La correspondencia física entre puertos y nodos sigue pendiente y puede consignarse como límite de cualquier explicación basada en el cableado.

| Prioridad | Trabajo y dependencia | Evidencia de cierre |
| --- | --- | --- |
| Integrar el informe definitivo | Reunir el inventario, las pruebas de comunicación MPI/NCCL, las campañas de inferencia 4/2 y 4/2/1 de Qwen y Llama, el diagnóstico de concurrencia, la capacidad de serving, el piloto y la matriz de SFT completo y el cierre de inferencia offline de Llama 3.1 70B. | Informe que identifique con qué cargas convienen cuatro nodos, cuándo bastan dos y qué admite Pegasus solo. Cada conclusión indicará su commit, campaña, variabilidad y confusores. [Índice de resultados](resultados/README.md). |
| En paralelo. Corroborar el mapa físico | Contrastar anuncios LLDP con la tabla MAC, los puertos del MikroTik y las etiquetas de cableado junto a quien administra la red. | Tabla nodo–interfaz–puerto–cable con fuente y grado de certeza por correspondencia. [Puertos anunciados y observaciones](cluster-cuatro-nodos.md#red-y-switch-observados). |
| Opcional. Refinar capacidad de serving | Si se requiere distinguir cuatro de dos nodos, probar tasas intermedias y ventanas más largas con una nueva autorización. | Fronteras con mayor resolución y evidencia sobre estabilidad de pendientes. [Intervalos observados](capacidad-serving.md#cierre-del-22-de-noviembre-de-2026). |
