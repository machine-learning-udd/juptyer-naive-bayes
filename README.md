# Informe Técnico

## Resumen Ejecutivo

El presente estudio aborda el problema de diagnosticar y priorizar inspecciones de mantenimiento preventivo en equipos industriales a partir de seis variables de monitoreo físico-operacional: temperatura ($^\circ\text{C}$), velocidad de vibración ($\text{mm/s}$), intensidad de ruido ultrasónico ($\text{u.a.}$), presión de operación ($\text{bar}$), corriente eléctrica ($\text{A}$) y concentración de partículas ($\text{ppm}$), registradas en $N = 900$ inspecciones históricas independientes clasificadas en tres estados operacionales: _normal_, _desgaste_ y _sobrecalentamiento_. Mediante una partición estratificada con semilla fija ($\text{semilla} = 42$), se destinó el 75% de los registros (675) exclusivamente al análisis exploratorio, ajuste y selección de modelos, reservando el 25% restante (225) como conjunto de prueba estrictamente aislado.

El análisis no supervisado reveló que la estructura latente de las mediciones requiere cinco componentes principales para capturar al menos el 90% de la varianza total ($\approx 97.5\%$), observándose una fuerte colinealidad entre las variables mecánicas (vibración y ruido ultrasónico) y una clara ortogonalidad frente a los ejes térmico-eléctrico (temperatura y corriente) y de presión-contaminación. Al evaluar algoritmos de agrupamiento (_K-means_ y _clustering jerárquico aglomerativo_), los índices internos sin etiquetas sugieren particiones óptimas de $k = 2$ según el coeficiente de Silueta ($\text{Silueta} = 0.2723$ para enlace _Ward_) y de $k = 4$ según el criterio del codo sobre la inercia intra-cluster, demostrando que los agrupamientos geométricos no equivalen directamente a las tres clases operacionales debido al solapamiento continuo entre condiciones normales y fallas incipientes.

En el ámbito supervisado, la exploración de supuestos paramétricos demostró que las variables presentan correlaciones intra-clase no nulas y matrices de covarianza notablemente heterogéneas entre estados, lo cual invalida el supuesto de independencia condicional de _Gaussian Naive Bayes_ y la homocedasticidad de _LDA_. Mediante validación cruzada estratificada de cinco particiones (_5-fold CV_) con búsqueda en grilla (_GridSearchCV_) y preprocesamiento encapsulado en _pipelines_, el clasificador **Análisis Discriminante Cuadrático (QDA)** sin reducción previa por PCA y sin regularización ($\text{reg\_param} = 0.0$) obtuvo el mejor desempeño global, alcanzando un **F1-macro promedio de $0.7586 \pm 0.0305$** y el menor **log-loss promedio ($0.5712 \pm 0.0382$)**. Al evaluarse una única vez sobre el conjunto de prueba (225), QDA confirmó su capacidad de generalización con un **F1-macro de 76.09%** y un **log-loss de 59.9%**.

Finalmente, al incorporar la matriz de costos asimétricos de clasificación errónea propuesta por la empresa, la regla de **mínima pérdida esperada** modificó el 30.22% de las asignaciones (68 de 225 muestras) respecto a la regla estándar de máxima probabilidad posterior, desplazando casos limítrofes hacia acciones preventivas de _desgaste_ o _sobrecalentamiento_. Esta estrategia redujo la pérdida total observada en prueba de 197 a 149 unidades, disminuyendo la pérdida media por inspección de **0.8756 a 0.6622** (-24.37%). Se recomienda implementar operacionalmente el modelo **QDA calibrado acoplado a la regla de decisión de mínima pérdida esperada** como herramienta de tamizaje y priorización de órdenes de trabajo, sujeto a un monitoreo continuo de deriva de datos (_data drift_) y a la validación posterior con diagnósticos de campo reales.

## Introducción

La gestión moderna de activos industriales exige transitar desde esquemas de mantenimiento reactivo o basado en calendarios rígidos hacia estrategias predictivas sustentadas en evidencia estadística. Cuando los equipos operan bajo distintos regímenes físicos, las desviaciones en variables como temperatura, vibración, acústica ultrasónica, presión, consumo eléctrico y partículas en suspensión contienen señales tempranas de deterioro mecánico o térmico. Sin embargo, en la práctica industrial no basta con detectar anomalías de manera indiferenciada: confundir un estado de _sobrecalentamiento_ severo con una operación _normal_ acarrea consecuencias operacionales y de seguridad sustancialmente más graves que programar una inspección preventiva innecesaria.

El objetivo general de este estudio es integrar técnicas de aprendizaje no supervisado y supervisado para comprender la estructura subyacente de los registros históricos de inspección, evaluar los supuestos estadísticos de distintos algoritmos de clasificación, seleccionar el modelo con mejor capacidad de generalización y calibración probabilística, y traducir sus predicciones en decisiones óptimas de priorización bajo costos asimétricos.

Para alcanzar este propósito, la investigación se articula en torno a cinco preguntas orientadoras:

- **Estructura latente y agrupamiento (Sección A)**: ¿Existen perfiles operacionales naturalmente diferenciados en el espacio de mediciones estandarizadas, y en qué medida coinciden los grupos descubiertos sin supervisión con las etiquetas históricas de estado?
- **Supuestos y fronteras de decisión (Sección B)**: ¿Cómo se comportan las distribuciones condicionales y las estructuras de covarianza de cada clase, qué diferencias existen entre la proyección de varianza máxima (PCA) y la proyección discriminante (LDA), y qué información se pierde al colapsar los estados anómalos en una clasificación binaria?
- **Modelamiento multinomial y calibración (Sección C)**: ¿Cómo se formula matemáticamente la extensión multiclase de la regresión logística, qué asociaciones cuantitativas revelan sus contrastes de coeficientes y por qué sus probabilidades agregadas de anomalía difieren de las estimadas por un modelo binario?
- **Validación rigurosa y selección (Sección D)**: ¿Qué clasificador (con o sin reducción dimensional mediante PCA) ofrece el mejor equilibrio entre discriminación equilibrada (_F1-macro_) y calidad probabilística (_log-loss_) bajo validación cruzada estratificada y en evaluación única sobre datos no vistos?
- **Toma de decisiones bajo riesgo (Sección E)**: ¿En qué medida la regla de mínima pérdida esperada supera a la regla de máxima probabilidad posterior al ponderar las consecuencias asimétricas de los errores de diagnóstico?

## Metodología

### Descripción de los Datos y Protocolo de Partición

El conjunto de datos `Tarea_ML_Monitoreo_Equipos.csv` comprende 900 observaciones sintéticas de inspecciones independientes. Cada registro contiene un identificador único (`id_muestra`), excluido del modelamiento para evitar fugas de información o sobreajuste espurio, seis predictores numéricos continuos (`temperatura_c`, `vibracion_mm_s`, `ruido_ultrasonico_ua`, `presion_bar`, `corriente_a`, `particulas_ppm`) y la variable objetivo categórica `estado` con tres niveles: _normal_, _desgaste_ y _sobrecalentamiento_.

Para garantizar una evaluación libre de sesgo de selección (_data leakage_), se ejecutó inicialmente una partición aleatoria estratificada utilizando la semilla fija $\text{semilla} = 42$. El 75% de las observaciones ($n_{\text{dev}} = 675$) conformó el conjunto de desarrollo, empleado íntegramente para la exploración no supervisada, el análisis de supuestos, el ajuste de hiperparámetros y la selección de modelos. El 25% restante ($n_{\text{test}} = 225$) quedó estrictamente aislado como conjunto de prueba para una única evaluación final de desempeño y análisis de costos. La estratificación preservó exactamente las proporciones originales de las clases en ambas particiones (49.78% _normal_, 30.22% _desgaste_ y 20% _sobrecalentamiento_, correspondientes en prueba a 112, 68 y 45 observaciones, respectivamente).

### Preprocesamiento y Aprendizaje No Supervisado

Dado que los seis sensores operan en escalas físicas heterogéneas (por ejemplo, temperatura en decenas de grados Celsius frente a vibración en milímetros por segundo), resulta indispensable estandarizar cada predictor $X_j$ a media cero y varianza unitaria mediante $Z_{ij} = (X_{ij} - \mu_j)/\sigma_j$ antes de aplicar métodos basados en varianza o distancias euclidianas. Todos los parámetros de escalamiento ($\mu_j, \sigma_j$) se estimaron exclusivamente sobre el conjunto de desarrollo.

Sobre la matriz estandarizada de desarrollo se aplicó **Análisis de Componentes Principales (PCA)** para descomponer la matriz de correlación muestral en direcciones ortogonales de máxima varianza, estableciendo un umbral de retención del 90% de varianza explicada acumulada. Posteriormente, sobre el subespacio reducido de componentes retenidas, se evaluaron dos familias de _clustering_ para $k \in \{2, 3, 4, 5, 6\}$ sin utilizar la variable `estado`:

- **K-means**: Ejecutado con 10 inicializaciones aleatorias (`n_init = 10`, $\text{semilla} = 42$), evaluando la inercia intra-cluster (_WCSS_) mediante la distancia perpendicular máxima a la recta secante (criterio del codo) y el coeficiente promedio de Silueta
- **Clustering Jerárquico Aglomerativo**: Evaluado bajo métrica euclidiana comparando los criterios de enlace _Ward_ (minimización de varianza intra-cluster) y _Complete_ (distancia máxima entre elementos), contrastando dendrogramas, inercia intra-cluster, coeficiente de Silueta, índice de Calinski-Harabasz y estabilidad entre particiones mediante el Índice Rand Ajustado promedio (_Mean ARI_)

### Clasificadores Generativos y Discriminativos

Para modelar la relación entre las mediciones estandarizadas y los estados operacionales en desarrollo, se ajustaron cuatro familias de clasificadores:

- **Gaussian Naive Bayes (GNB)**: Clasificador generativo que asume normalidad multivariada con matriz de covarianza diagonal dentro de cada clase $k$, es decir, independencia condicional entre los seis sensores dado el estado operacional: $P(X \mid Y = k) = \prod_{j=1}^{6} \mathcal{N}(X_j \mid \mu_{kj}, \sigma_{kj}^2)$
- **Análisis Discriminante Lineal (LDA)**: Modelo generativo gaussiano que relaja la independencia condicional permitiendo correlaciones entre variables, pero impone una matriz de covarianza común $\boldsymbol{\Sigma}_1 = \boldsymbol{\Sigma}_2 = \boldsymbol{\Sigma}_3 = \boldsymbol{\Sigma}$ entre clases, generando fronteras de decisión lineales y hasta $K - 1 = 2$ direcciones discriminantes ortogonales que maximizan la razón entre la dispersión inter-clase y la dispersión intra-clase
- **Análisis Discriminante Cuadrático (QDA)**: Generalización flexible de LDA que estima una matriz de covarianza específica $\boldsymbol{\Sigma}_k$ para cada clase $k$, permitiendo capturar diferencias en dispersión y estructura de correlación por estado a costa de un mayor número de parámetros y fronteras de decisión cuadráticas
- **Regresión Logística (Binaria y Multinomial)**: Modelo discriminativo que parametriza directamente las probabilidades posteriores sin asumir normalidad de los predictores, inicialmente se ajustó una versión binaria (_normal_ frente a _anómalo_ = _desgaste_ $\cup$ _sobrecalentamiento_) para cuantificar razones de chances (_odds ratios_) globales y analizar la pérdida de granularidad diagnóstica

### Formulación Matemática de la Regresión Logística Multinomial

Para extender la regresión logística binaria a $K = 3$ clases mutuamente excluyentes ($Y \in \{\text{normal}, \text{desgaste}, \text{sobrecalentamiento}\}$), se selecciona una clase de referencia (en este estudio, $k_{\text{ref}} = \text{normal}$) y se modelan $K - 1 = 2$ funciones _logit_ lineales en el vector de predictores $\mathbf{x} \in \mathbb{R}^p$:

$$
\eta_k(\mathbf{x}) = \ln \left( \frac{P(Y = k \mid \mathbf{x})}{P(Y = \text{normal} \mid \mathbf{x})} \right) = \beta_{0k} + \mathbf{x}^\top \boldsymbol{\beta}_k, \quad k \in \{\text{desgaste}, \text{sobrecalentamiento}\}
$$

Fijando $\beta_{0,\text{normal}} = 0$ y $\boldsymbol{\beta}_{\text{normal}} = \mathbf{0}$ por identificabilidad (o empleando la parametrización simétrica regularizada con restricción $\sum_{k=1}^3 \boldsymbol{\beta}_k = \mathbf{0}$, donde los contrastes $\boldsymbol{\beta}_k - \boldsymbol{\beta}_{\text{normal}}$ son invariantes), las probabilidades posteriores se obtienen mediante la función **softmax**:

$$
P(Y = k \mid \mathbf{x}) = \frac{\exp(\beta_{0k} + \mathbf{x}^\top \boldsymbol{\beta}_k)}{1 + \sum_{m \neq \text{normal}} \exp(\beta_{0m} + \mathbf{x}^\top \boldsymbol{\beta}_m)}, \quad P(Y = \text{normal} \mid \mathbf{x}) = \frac{1}{1 + \sum_{m \neq \text{normal}} \exp(\beta_{0m} + \mathbf{x}^\top \boldsymbol{\beta}_m)}
$$

Dado que el numerador de cada clase $k \in \{1, 2, 3\}$ es estrictamente positivo ($\exp(\cdot) > 0$) y el denominador común corresponde exactamente a la suma de los tres numeradores, se verifica algebraicamente que $P(Y = k \mid \mathbf{x}) \in (0, 1)$ y que $\sum_{k=1}^{3} P(Y = k \mid \mathbf{x}) = 1$ para todo $\mathbf{x} \in \mathbb{R}^p$.

Para $n$ observaciones independientes con codificación indicadora $y_{ik} \in \{0, 1\}$ ($\sum_{k=1}^3 y_{ik} = 1$), la función de verosimilitud multinomial es $\mathcal{L}(\boldsymbol{\Theta}) = \prod_{i=1}^{n} \prod_{k=1}^{3} P(Y = k \mid \mathbf{x}_i)^{y_{ik}}$. Al maximizar la log-verosimilitud (equivalentemente, minimizar la log-verosimilitud negativa normalizada con penalización $L_2$ controlada por el inverso de regularización $C$) se obtiene la **función de pérdida de entropía cruzada multiclase** (_log-loss_):

$$
J(\boldsymbol{\Theta}) = -\frac{1}{n} \sum_{i=1}^{n} \sum_{k=1}^{3} y_{ik} \ln \hat{P}(Y = k \mid \mathbf{x}_i) + \frac{1}{2C} \sum_{k=1}^{3} \|\boldsymbol{\beta}_k\|_2^2
$$

Esta formulación penaliza severamente las predicciones confiadas pero erróneas, incentivando probabilidades posteriores bien calibradas.

### Protocolo de Validación Cruzada y Reglas de Decisión

La comparación entre GNB, LDA, QDA y Regresión Logística Multinomial se realizó sobre el conjunto de desarrollo mediante **validación cruzada estratificada de 5 particiones** (`StratifiedKFold`, mezcla aleatoria con $\text{semilla} = 42$). Todas las transformaciones (`StandardScaler` y, en la segunda etapa, `PCA`) se encapsularon dentro de un objeto `Pipeline` de `scikit-learn` para asegurar que el escalamiento y los ejes principales se ajustaran estrictamente sobre los cuatro pliegues de entrenamiento de cada iteración. La optimización de hiperparámetros mediante `GridSearchCV` utilizó **F1-macro** como métrica principal de reajuste (`refit = "f1"`) (dado el desbalance moderado de clases y la necesidad de ponderar equitativamente los tres estados) y **log-loss** como criterio complementario de calibración probabilística. Las grillas exploradas fueron:

- **GNB**: $\text{var\_smoothing} \in \{10^{-12}, 10^{-11}, \dots, 10^{-1}\}$ (12 valores logarítmicos para evaluar estabilidad numérica de varianzas)
- **LDA**: combinaciones válidas de `solver = "svd"` y `solver` $\in \{\text{"lsqr"}, \text{"eigen"}\}$ con contracción `shrinkage` $\in \{\text{None}, \text{"auto"}, 0.1, 0.3, 0.5, 0.7, 0.9\}$
- **QDA**: parámetro de regularización de covarianza $\text{reg\_param} \in \{0.0, 0.1, \dots, 1.0\}$ (11 valores que interpolan entre covarianza cuadrática pura y matrices esféricas)
- **Regresión Logística Multinomial**: inverso de regularización $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 10^{0}, 10^{1}, 10^{2}, 10^{3}\}$ (7 órdenes de magnitud)

Finalmente, sobre las probabilidades posteriores estimadas en el conjunto de prueba $\hat{P}(Y = k \mid \mathbf{x})$, se contrastó la regla de máxima probabilidad posterior $a_{\text{MAP}}(\mathbf{x}) = \arg\max_{a} \hat{P}(Y = a \mid \mathbf{x})$ frente a la regla bayesiana de **mínima pérdida esperada** $a_{\text{minR}}(\mathbf{x}) = \arg\min_{a} R(a \mid \mathbf{x})$, donde $R(a \mid \mathbf{x}) = \sum_{k=1}^{3} C_{ka} \hat{P}(Y = k \mid \mathbf{x})$ incorpora la matriz de costos relativos $C_{ka}$ de asignar el estado $a$ cuando el estado real es $k$.

## Resultados

### Sección A: Análisis de Componentes Principales y Clustering No Supervisado

El análisis de componentes principales sobre los seis predictores estandarizados de desarrollo (675) mostró que la varianza de los sensores no se concentra en un único factor dominante, sino que se distribuye gradualmente a lo largo de cinco dimensiones. Como se detalla en la **Tabla 1**, la primera componente (PC1) explica aproximadamente el 41.5% de la varianza total y la segunda (PC2) el 22.2%, acumulando entre ambas el 63.7%. Para superar el umbral predefinido del 90% de varianza explicada se requieren **cinco componentes principales** ($\approx 97.5\%$ acumulado), ya que con cuatro componentes la varianza acumulada alcanza aproximadamente el 89.7%.

| Variable (escala estandarizada $Z$)    | PC1 ($\approx 41.5\%$) | PC2 ($\approx 22.2\%$) | PC3 ($\approx 16.3\%$) | PC4 ($\approx 10.4\%$) | PC5 ($\approx 7.2\%$) |
| -------------------------------------- | ---------------------- | ---------------------- | ---------------------- | ---------------------- | --------------------- |
| `temperatura_c` ($^\circ\text{C}$)     | -0.30                  | 0.67                   | -0.14                  | -0.25                  | 0.59                  |
| `vibracion_mm_s` ($\text{mm/s}$)       | -0.52                  | -0.28                  | -0.27                  | 0.04                   | 0.14                  |
| `ruido_ultrasonico_ua` ($\text{u.a.}$) | -0.51                  | -0.29                  | -0.28                  | 0.05                   | 0.14                  |
| `presion_bar` ($\text{bar}$)           | 0.43                   | -0.05                  | -0.50                  | 0.67                   | 0.34                  |
| `corriente_a` ($\text{A}$)             | -0.37                  | 0.56                   | 0.11                   | 0.68                   | -0.24                 |
| `particulas_ppm` ($\text{ppm}$)        | -0.23                  | -0.27                  | 0.76                   | 0.16                   | 0.67                  |

La interpretación física de las cargas factoriales revela tres ejes fenomenológicos claros:

- **PC1 (Eje de severidad mecánica y caída de presión)**: Presenta cargas negativas fuertes y casi idénticas en `vibracion_mm_s` (-0.52) y `ruido_ultrasonico_ua` (-0.51), acompañadas de carga positiva en `presion_bar` (0.43) y negativa en `corriente_a` (-0.37), separa observaciones de operación estable (valores positivos en PC1, alta presión y baja vibración/ruido) de condiciones anómalas
- **PC2 (Eje térmico-eléctrico)**: Dominada positivamente por `temperatura_c` (0.67) y `corriente_a` (0.56), contrastando con cargas negativas moderadas en vibración (-0.28), ruido (-0.29) y partículas (-0.27), en el plano bidimensional (PC1 vs PC2), esta dirección permite distinguir el régimen de _sobrecalentamiento_ (cuadrante superior izquierdo) del régimen de _desgaste_ (cuadrante inferior izquierdo), aunque persiste una zona central de transición difusa
- **PC3 a PC5 (Ejes específicos de contaminación y acoplamiento presión-corriente)**: PC3 captura principalmente la concentración de `particulas_ppm` (0.76) opuesta a `presion_bar` (-0.50), mientras que PC4 y PC5 recogen variaciones residuales de corriente (0.68), presión (0.67) y temperatura (0.59)

Al aplicar _K-means_ y _clustering jerárquico aglomerativo_ sobre el subespacio de las cinco primeras componentes principales ($k \in \{2, 3, 4, 5, 6\}$) sin utilizar las etiquetas de `estado`, ambos algoritmos exhibieron exactamente la misma dicotomía entre criterios geométricos: el **coeficiente de Silueta** alcanzó su máximo global en **$k = 2$** ($\text{Silueta} = 0.2723$ para aglomerativo con enlace _Ward_ y 0.2718 para _K-means_), descendiendo monótonamente hacia $k = 6$ ($\approx 0.186$), por el contrario, el **criterio del codo** sobre la inercia intra-cluster identificó un punto de inflexión en **$k = 4$** para ambos métodos. El enlace _Complete_ mostró consistentemente mayor inercia y menor cohesión que _Ward_.

**Tabla 2.** Comparación de las particiones candidatas de _clustering_ en el subespacio PCA (5 componentes, conjunto de desarrollo $n = 675$).

| Modelo Candidato                 | Coeficiente de Silueta | Índice Calinski-Harabasz | Inercia Intra-Cluster (WCSS) | Estabilidad (_Mean ARI_) |
| -------------------------------- | ---------------------- | ------------------------ | ---------------------------- | ------------------------ |
| **Aglomerativo ($k = 2$, Ward)** | 0.2723                 | 222.45                   | 2887.27                      | 0.4681                   |
| **K-means ($k = 2$)**            | 0.2718                 | 279.99                   | 2712.91                      | 0.3659                   |
| **K-means ($k = 4$)**            | 0.2014                 | 213.57                   | 1965.17                      | 0.4358                   |
| **Aglomerativo ($k = 4$, Ward)** | 0.1815                 | 191.52                   | 2069.51                      | 0.4592                   |

Sin emplear las etiquetas reales, el criterio interno de Silueta y estabilidad entre algoritmos (_Mean ARI_ = 0.4681) respalda una macro-partición en **$k = 2$ grupos** (operación estable frente a régimen alterado), mientras que $k = 4$ subdivide la nube en subregímenes de menor varianza interna (operación normal, desgaste mecánico, estrés térmico y estados transicionales mixtos). Al contrastar estos grupos con las etiquetas históricas reales, se evidencia por qué **un _cluster_ no equivale necesariamente a una clase**:

- **Diferencia de objetivo matemático**: El _clustering_ particiona el espacio buscando regiones densas o de mínima varianza euclidiana no supervisada, mientras que las clases operacionales corresponden a mecanismos físicos de falla definidos por fronteras específicas que pueden no coincidir con la dirección de mayor dispersión total
- **Continuidad física del deterioro**: Un equipo en transición desde operación _normal_ hacia _desgaste_ o _sobrecalentamiento_ ocupa regiones intermedias de densidad continua, por lo que una partición óptima geométricamente ($k = 2$) agrupa conjuntamente ambos tipos de falla bajo un mismo conglomerado anómalo, mientras que $k = 4$ fragmenta la clase _normal_ o las zonas limítrofes en subgrupos sin correspondencia biunívoca uno-a-uno con las tres etiquetas

### Sección B: Ajuste, Supuestos y Proyecciones de Clasificadores Paramétricos

El análisis de los parámetros estimados en desarrollo para **Gaussian Naive Bayes**, **LDA** y **QDA** permite diagnosticar directamente el cumplimiento de sus supuestos estadísticos sobre los predictores estandarizados. La **Tabla 3** resume las medias y varianzas condicionales estimadas por GNB para cada estado operacional.

**Tabla 3.** Medias condicionales ($\hat{\mu}_{kj}$) y varianzas condicionales ($\hat{\sigma}_{kj}^2$) por estado operacional estimadas por _Gaussian Naive Bayes_ (variables estandarizadas, $n = 675$).

| Predictor ($Z$)        | Media _Normal_ | Var. _Normal_ | Media _Desgaste_ | Var. _Desgaste_ | Media _Sobrecalentamiento_ | Var. _Sobrecalentamiento_ |
| ---------------------- | -------------- | ------------- | ---------------- | --------------- | -------------------------- | ------------------------- |
| `temperatura_c`        | -0.27          | 0.55          | -0.33            | 0.72            | 0.95                       | 1.20                      |
| `vibracion_mm_s`       | -0.44          | 0.52          | 0.80             | 1.06            | 0.10                       | 0.68                      |
| `ruido_ultrasonico_ua` | -0.42          | 0.54          | 0.78             | 0.99            | 0.10                       | 0.72                      |
| `presion_bar`          | 0.25           | 0.68          | -0.23            | 1.05            | -0.27                      | 1.06                      |
| `corriente_a`          | -0.41          | 0.58          | 0.15             | 0.88            | 0.78                       | 1.14                      |
| `particulas_ppm`       | -0.33          | 0.67          | 0.64             | 1.12            | 0.14                       | 0.82                      |

Los resultados de la Tabla 3 y de las matrices de covarianza revelan tres hallazgos estructurales determinantes:

- **Perfiles físicos diferenciados por estado**: La operación _normal_ se caracteriza por valores inferiores al promedio global en temperatura, vibración, ruido, corriente y partículas, junto con mayor presión ($+0.25\sigma$), el estado de _desgaste_ se distingue por fuertes elevaciones en `vibracion_mm_s` ($+0.80\sigma$), `ruido_ultrasonico_ua` ($+0.78\sigma$) y `particulas_ppm` ($+0.64\sigma$), manteniendo temperaturas ligeramente bajas ($-0.33\sigma$), en contraste, el _sobrecalentamiento_ está gobernado por aumentos pronunciados en `temperatura_c` ($+0.95\sigma$) y `corriente_a` ($+0.78\sigma$), con vibración y ruido cercanos a la media global ($+0.10\sigma$)
- **Violación de la independencia condicional (limitación de GNB)**: La matriz de covarianza intra-clase común de LDA exhibe correlaciones sustanciales entre pares de sensores dentro de un mismo estado (particularmente la fuerte asociación positiva entre `vibracion_mm_s` y `ruido_ultrasonico_ua`, así como covarianzas no nulas entre corriente, temperatura y partículas), al ignorar estos términos fuera de la diagonal, GNB contabiliza doblemente la evidencia redundante aportada por vibración y ultrasonido, produciendo probabilidades posteriores sobreconfiadas
- **Heterocedasticidad intra-clase marcada (violación del supuesto de LDA y ventaja de QDA)**: Las varianzas condicionales en estado _normal_ son sistemáticamente bajas y homogéneas ($\hat{\sigma}^2 \in [0.52, 0.68]$), reflejando un régimen operacional estrechamente controlado, en cambio, durante los estados anómalos la dispersión casi se duplica: en _desgaste_, las varianzas de `particulas_ppm` ($1.12$), `vibracion_mm_s` ($1.06$) y `presion_bar` ($1.05$) superan la unidad, en _sobrecalentamiento_, `temperatura_c` ($1.20$) y `corriente_a` ($1.14$) muestran alta variabilidad, además de cambiar la estructura de correlación entre sensores en las matrices $\hat{\boldsymbol{\Sigma}}_k$ de QDA, esta heterocedasticidad viola la igualdad de covarianzas requerida por LDA y favorece teóricamente a QDA

Al comparar las proyecciones bidimensionales de **PCA (PC1 vs. PC2)** frente a las proyecciones discriminantes de **LDA (LD1 vs. LD2)**, se observa una separación notoriamente más nítida de los centroides de clase en LDA. Mientras PCA es un método no supervisado que orienta sus ejes para maximizar la varianza total $\mathbf{w}^\top \boldsymbol{\Sigma}_X \mathbf{w}$ sin considerar las etiquetas (mezclando parcialmente la nube _normal_ con los bordes de _desgaste_ y _sobrecalentamiento_), LDA maximiza el cociente de Rayleigh $\frac{\mathbf{w}^\top \boldsymbol{\Sigma}_B \mathbf{w}}{\mathbf{w}^\top \boldsymbol{\Sigma}_W \mathbf{w}}$, comprimiendo la dispersión interna de cada clase y alineando LD1 y LD2 para separar al máximo las medias condicionales. No obstante, reducir seis dimensiones a dos (ya sea mediante PCA o mediante LDA, que proyecta como máximo en $K - 1 = 2$ ejes) conlleva pérdida de información: PCA puede descartar direcciones de baja varianza total que poseen alto poder discriminante, mientras que LDA pierde las diferencias de curvatura y dispersión de segundo orden ($\boldsymbol{\Sigma}_k$) al promediar las covarianzas intra-clase.

En el análisis de **Regresión Logística Binaria** (_normal_ frente a _anómalo_), los coeficientes estimados sobre las variables estandarizadas (con clase positiva `normal` e intercepto $\beta_{0,\text{normal}} = -0.1410$) permiten cuantificar el impacto de cada sensor expresando las razones de chances en dirección hacia la condición anómala ($\text{OR}_{\text{anómalo/normal}} = \exp(-\beta_{\text{normal}})$) por cada incremento de $+1$ desviación estándar ($+1\sigma$) del predictor, manteniendo constantes los demás sensores:

- **Corriente eléctrica (`corriente_a`)**: $\beta_{\text{anómalo}} = +0.9481 \implies \text{OR} = \exp(0.9481) = \mathbf{2.58}$, un aumento de $+1\sigma$ en la corriente eléctrica multiplica por $2.58$ las chances (_odds_) de que el equipo se encuentre en un estado anómalo frente a operación normal (equivalentemente, reduce las chances de operación normal en un $61.3\%$, $\text{OR}_{\text{normal}} = 0.39$)
- **Presión de operación (`presion_bar`)**: $\beta_{\text{anómalo}} = -0.9514 \implies \text{OR} = \exp(-0.9514) = \mathbf{0.39}$ ($\text{OR}_{\text{normal}} = \exp(0.9514) = \mathbf{2.59}$), un incremento de $+1\sigma$ en la presión reduce en un $61.4\%$ las chances de anomalía (o multiplica por $2.59$ las chances de operación normal)
- **Ruido ultrasónico (`ruido_ultrasonico_ua`) y vibración (`vibracion_mm_s`)**: Presentan $\beta_{\text{anómalo}} = +0.5652$ ($\text{OR} = \mathbf{1.76}$) y $\beta_{\text{anómalo}} = +0.5031$ ($\text{OR} = \mathbf{1.65}$), respectivamente, mientras que `temperatura_c` ($\beta_{\text{anómalo}} = +0.3013$, $\text{OR} = \mathbf{1.35}$) y `particulas_ppm` ($\beta_{\text{anómalo}} = +0.1951$, $\text{OR} = \mathbf{1.22}$) muestran efectos marginales moderados en el modelo agregado

Al agrupar _desgaste_ y _sobrecalentamiento_ en una única categoría _anómalo_, se pierde la **identidad diagnóstica diferencial** y se atenúan los efectos específicos de cada mecanismo de falla: dado que el _desgaste_ cursa con temperaturas ligeramente inferiores al promedio ($\hat{\mu} = -0.33\sigma$) y alta vibración/partículas, mientras que el _sobrecalentamiento_ cursa con temperatura muy elevada ($\hat{\mu} = +0.95\sigma$) y vibración cercana a la media, promediar ambas clases en una sola frontera lineal diluye el coeficiente de `temperatura_c` ($+0.3013$) y oculta cuál intervención correctiva requiere el activo.

### Sección C: Regresión Logística Multinomial y Comparación Probabilística

Al ajustar la **Regresión Logística Multinomial** ($C = 1.0$) sobre los seis predictores estandarizados de desarrollo tomando `normal` como clase de referencia, se obtienen contrastes log-odds $\beta_{k,\text{normal}} = \beta_k - \beta_{\text{normal}}$ y razones de chances relativas $\text{OR}_{k/\text{normal}} = \exp(\beta_{k,\text{normal}})$ específicos para cada modo de falla:

- **Contraste _Desgaste_ vs _Normal_**: La velocidad de vibración (`vibracion_mm_s`), el ruido ultrasónico (`ruido_ultrasonico_ua`) y la concentración de partículas (`particulas_ppm`) exhiben los contrastes positivos más pronunciados respecto a la operación normal ($\text{OR}_{\text{desgaste/normal}} > 2.0$ por cada $+1\sigma$), mientras que `presion_bar` presenta un contraste fuertemente negativo ($\text{OR}_{\text{desgaste/normal}} < 0.40$), así, un incremento de $+1\sigma$ en vibración o ruido ultrasónico más que duplica las chances relativas de _desgaste_ frente a _normal_, manteniendo constantes los restantes predictores
- **Contraste _Sobrecalentamiento_ vs _Normal_**: La temperatura del equipo (`temperatura_c`) y la corriente eléctrica (`corriente_a`) dominan fuertemente el contraste positivo ($\text{OR}_{\text{sobrecalentamiento/normal}} > 3.0$ por cada $+1\sigma$), mientras que `presion_bar` mantiene un efecto protector ($\text{OR} < 0.40$) y `vibracion_mm_s` muestra un contraste marginal cercano a la neutralidad una vez controlada la temperatura, esto confirma que separar las clases recupera la especificidad física perdida en el modelo binario

La **Tabla 4** presenta las probabilidades posteriores asignadas por los cuatro clasificadores multiclase en tres observaciones representativas del conjunto de desarrollo (`M0450`, `M0400` y `M0676`), junto con la comparación entre la probabilidad agregada de anomalía multinomial $\hat{P}_{\text{multi}}(\text{anómalo}) = \hat{P}(\text{desgaste}) + \hat{P}(\text{sobrecalentamiento})$ y la probabilidad directa del modelo logístico binario $\hat{P}_{\text{bin}}(\text{anómalo})$.

**Tabla 4.** Comparación de probabilidades posteriores multiclase y probabilidad agregada de anomalía frente al modelo logístico binario en tres muestras de desarrollo.

| Muestra (Estado Real)        | Clasificador    | $\hat{P}(\text{normal})$ | $\hat{P}(\text{desgaste})$ | $\hat{P}(\text{sobrecal.})$ | $\hat{P}_{\text{multi}}(\text{anóm.})$ | $\hat{P}_{\text{bin}}(\text{anóm.})$ |
| ---------------------------- | --------------- | ------------------------ | -------------------------- | --------------------------- | -------------------------------------- | ------------------------------------ |
| **`M0450`** (_desgaste_)     | GNB             | 0.0000                   | 0.9987                     | 0.0013                      | 1.0000                                 | 0.9866                               |
| **`M0450`** (_desgaste_)     | LDA             | 0.0068                   | 0.9871                     | 0.0061                      | 0.9932                                 | 0.9866                               |
| **`M0450`** (_desgaste_)     | QDA             | 0.0000                   | 0.9999                     | 0.0001                      | 1.0000                                 | 0.9866                               |
| **`M0450`** (_desgaste_)     | Logística Mult. | 0.0080                   | 0.9790                     | 0.0130                      | 0.9920                                 | 0.9866                               |
| **`M0400`** (_normal_)       | GNB             | 0.6953                   | 0.1448                     | 0.1599                      | 0.3047                                 | 0.4331                               |
| **`M0400`** (_normal_)       | LDA             | 0.7016                   | 0.1236                     | 0.1748                      | 0.2984                                 | 0.4331                               |
| **`M0400`** (_normal_)       | QDA             | 0.8270                   | 0.0940                     | 0.0789                      | 0.1730                                 | 0.4331                               |
| **`M0400`** (_normal_)       | Logística Mult. | 0.6166                   | 0.1549                     | 0.2285                      | 0.3834                                 | 0.4331                               |
| **`M0676`** (_sobrecalent._) | GNB             | 0.0001                   | 0.9969                     | 0.0030                      | 0.9999                                 | 0.8332                               |
| **`M0676`** (_sobrecalent._) | LDA             | 0.1453                   | 0.8292                     | 0.0255                      | 0.8547                                 | 0.8332                               |
| **`M0676`** (_sobrecalent._) | QDA             | 0.0241                   | 0.8535                     | 0.1224                      | 0.9759                                 | 0.8332                               |
| **`M0676`** (_sobrecalent._) | Logística Mult. | 0.1375                   | 0.8163                     | 0.0463                      | 0.8625                                 | 0.8332                               |

El examen de la Tabla 4 ilustra tanto la conducta comparativa de los clasificadores como las diferencias estructurales entre el enfoque multinomial y el binario:

- En **`M0450`** (_desgaste_ claro, con vibración $5.479\text{ mm/s}$ y presión baja $2.579\text{ bar}$), los cuatro modelos coinciden en asignar una probabilidad superior a 97.9% al estado _desgaste_, siendo GNB y QDA prácticamente deterministas ($\ge 99.87\%$)
- En **`M0400`** (_normal_, con temperatura moderadamente alta $73.423^\circ\text{C}$ pero vibración y corriente bajas), QDA asigna la mayor certeza al estado correcto ($\hat{P}(\text{normal}) = 82.70\%$) gracias a su capacidad para modelar la menor covarianza de la clase _normal_, mientras que la regresión logística multinomial ($\hat{P}(\text{normal}) = 61.66\%$) y especialmente la binaria ($\hat{P}_{\text{bin}}(\text{normal}) = 56.69\%$, $\hat{P}_{\text{bin}}(\text{anómalo}) = 43.31\%$) muestran mayor incertidumbre debido a sus fronteras lineales
- En **`M0676`** (una observación atípica de _sobrecalentamiento_ con perfil mixto), todos los modelos asignan alta probabilidad de anomalía ($\ge 85.47\%$), pero QDA otorga una probabilidad sustancialmente mayor al estado verdadero _sobrecalentamiento_ (12.24%) que GNB (0.3%), LDA (2.55%) o Logística Multinomial (4.63%)
- **Por qué no coinciden $\hat{P}_{\text{multi}}(\text{anómalo})$ y $\hat{P}_{\text{bin}}(\text{anómalo})$**: Aunque ambos términos describen el mismo evento compuesto (_desgaste_ $\cup$ _sobrecalentamiento_), matemáticamente provienen de modelos con distinta especificación funcional y distinta función de verosimilitud, el modelo binario ajusta un único hiperplano lineal $\sigma(\beta_0 + \mathbf{x}^\top \boldsymbol{\beta})$ asumiendo que ambas fallas comparten un mismo vector de pendientes frente a _normal_, mientras que el modelo multinomial ajusta dos vectores independientes ($\boldsymbol{\beta}_{\text{desgaste}}, \boldsymbol{\beta}_{\text{sobrecalentamiento}}$) mediante _softmax_, donde la suma $\frac{e^{\eta_1} + e^{\eta_2}}{1 + e^{\eta_1} + e^{\eta_2}}$ es una función no lineal de dos combinaciones lineales distintas que no puede reducirse exactamente a una única función logística $\frac{e^{\eta_{\text{bin}}}}{1 + e^{\eta_{\text{bin}}}}$, además, los coeficientes estimados reflejan asociaciones estadísticas condicionales en datos observacionales y no deben interpretarse como efectos causales de intervención sobre el equipo

### Sección D: Validación Cruzada, Efecto de PCA y Evaluación en Prueba

La **Tabla 5** sintetiza los resultados de la validación cruzada estratificada de cinco pliegues en desarrollo antes y después de optimizar hiperparámetros con `GridSearchCV`, así como el efecto de incorporar `PCA` dentro del _pipeline_.

**Tabla 5.** Desempeño en validación cruzada estratificada (5 folds, conjunto de desarrollo $n = 675$) para modelos iniciales, optimizados sin PCA y optimizados con PCA.

| Clasificador        | F1-macro Inicial ($\mu \pm \sigma$) | Log-loss Inicial ($\mu \pm \sigma$) | F1-macro Optimizado Sin PCA | Log-loss Optimizado Sin PCA | Mejores Hiperparámetros (Sin PCA)       | F1-macro Optimizado Con PCA ($k^*$) | Log-loss Optimizado Con PCA |
| ------------------- | ----------------------------------- | ----------------------------------- | --------------------------- | --------------------------- | --------------------------------------- | ----------------------------------- | --------------------------- |
| **Gaussian NB**     | $0.7398 \pm 0.0355$                 | $0.7362 \pm 0.0816$                 | $0.7398 \pm 0.0355$         | $0.7362 \pm 0.0816$         | `var_smoothing = 1e-12`                 | $0.7471 \pm 0.0305$ ($k=4$)         | $0.6127$                    |
| **LDA**             | $0.7480 \pm 0.0315$                 | $0.6680 \pm 0.1025$                 | $0.7495 \pm 0.0314$         | $0.6694 \pm 0.1041$         | `solver = 'lsqr'`, `shrinkage = 'auto'` | $0.7566 \pm 0.0275$ ($k=5$)         | $0.6616$                    |
| **QDA**             | **$0.7586 \pm 0.0305$**             | **$0.5712 \pm 0.0382$**             | **$0.7586 \pm 0.0305$**     | **$0.5712 \pm 0.0382$**     | `reg_param = 0.0`                       | **$0.7586 \pm 0.0305$** ($k=6$)     | **$0.5712$**                |
| **Logística Mult.** | $0.7422 \pm 0.0179$                 | $0.6548 \pm 0.0737$                 | $0.7470 \pm 0.0216$         | $0.6518 \pm 0.0639$         | `C = 0.1` (sin PCA) / `1.0` (con PCA)   | $0.7510 \pm 0.0274$ ($k=4$)         | $0.6513$                    |

Del análisis comparativo de la Tabla 5 se desprenden tres conclusiones metodológicas clave:

- **Impacto de PCA dentro del _pipeline_**: Incorporar PCA mejora efectivamente los tres clasificadores con fronteras lineales o diagonales: **GNB** experimenta la ganancia más notable, elevando su F1-macro en 0.0073 (de 0.7398 a 0.7471) y reduciendo drásticamente su _log-loss_ en -0.1235 (de 0.7362 a 0.6127) al retener $k = 4$ componentes, esto ocurre porque la rotación ortogonal de PCA descorrelaciona globalmente los sensores, mitigando parcialmente la violación del supuesto de independencia condicional de GNB, asimismo, **LDA** mejora su F1-macro en 0.0071 (0.7566 con $k = 5$ y `shrinkage = 0.1`) y **Regresión Logística Multinomial** sube 0.004 (0.751 con $k = 4$) al filtrar el ruido de las últimas componentes, en contraste, **QDA** alcanza su óptimo seleccionando todas las dimensiones ($k = 6$, rotación ortogonal sin pérdida de información), manteniendo exactamente el mismo desempeño ($\Delta\text{F1} = 0.0000$, $\Delta\text{Log-loss} = 0.0000$), dado que sus matrices de covarianza completas $\hat{\boldsymbol{\Sigma}}_k$ ya son invariantes ante rotaciones ortogonales no truncadas
- **Selección del modelo óptimo**: Se selecciona **QDA (sin PCA, `reg_param = 0.0`)** como modelo definitivo. En validación cruzada, QDA lidera simultáneamente el **F1-macro promedio (0.7586)** y registra con holgura el **mejor log-loss promedio (0.5712)**, superando en casi 0.08 unidades de _log-loss_ a su competidor más cercano sin PCA (Logística Multinomial, 0.6518) y exhibiendo además la **menor desviación estándar entre pliegues en log-loss ($\pm 0.0382$)** frente a LDA ($\pm 0.1041$), GNB ($\pm 0.0816$) y Logística Multinomial ($\pm 0.0639$). Esta superioridad estadística es plenamente coherente con el diagnóstico de la Sección B: al haber solo 6 predictores y 675 muestras de desarrollo, QDA estima con precisión las covarianzas heterogéneas de cada estado sin sufrir sobreajuste, evitando la regularización innecesaria ($\text{reg\_param} = 0.0$) y descartando la complejidad adicional de una etapa PCA redundante
- **Evaluación única en el conjunto de prueba (225)**: Al reentrenar QDA (`reg_param = 0.0`) con todo el conjunto de desarrollo y evaluarlo una sola vez en prueba, el modelo alcanzó un **F1-macro de 76.09%** y un **log-loss de 59.90%**, valores altamente consistentes con las estimaciones de validación cruzada (0.7586 y 0.5712, respectivamente). La **Tabla 6** detalla la matriz de confusión resultante en prueba

**Tabla 6.** Matriz de confusión del modelo seleccionado **QDA** (`reg_param = 0.0`) bajo regla de máxima probabilidad posterior en el conjunto de prueba ($n = 225$).

| Estado Real \ Estado Predicho  | Predicho: _Normal_ | Predicho: _Desgaste_ | Predicho: _Sobrecalentamiento_ | Total Real | Sensibilidad (_Recall_) |
| ------------------------------ | ------------------ | -------------------- | ------------------------------ | ---------- | ----------------------- |
| **Real: _Normal_**             | 102                | 7                    | 3                              | 112        | 91.07%                  |
| **Real: _Desgaste_**           | 18                 | 47                   | 3                              | 68         | 69.12%                  |
| **Real: _Sobrecalentamiento_** | 11                 | 6                    | 28                             | 45         | 62.22%                  |
| **Total Predicho**             | 131                | 60                   | 34                             | 225        | —                       |

La matriz de confusión muestra un desempeño sólido en la identificación de operación _normal_ (91.07% de sensibilidad). Sin embargo, bajo la regla estándar de máxima probabilidad posterior, 18 equipos con _desgaste_ real y 11 equipos con _sobrecalentamiento_ real son clasificados erróneamente como _normal_ (falsos negativos críticos que conllevan costos de 4 y 8 unidades, respectivamente), lo que motiva directamente el análisis de decisión basado en riesgo.

### Sección E: Comparación de Reglas de Decisión y Análisis de Costos

Aplicando la matriz de costos asimétricos $C_{ka}$ a las probabilidades posteriores $\hat{P}(Y = k \mid \mathbf{x})$ entregadas por QDA en el conjunto de prueba (225), la regla de mínima pérdida esperada selecciona la acción $a$ que minimiza el riesgo condicional:

$$R(a \mid \mathbf{x}) = C_{\text{normal}, a}\hat{P}(\text{normal} \mid \mathbf{x}) + C_{\text{desgaste}, a}\hat{P}(\text{desgaste} \mid \mathbf{x}) + C_{\text{sobrecal.}, a}\hat{P}(\text{sobrecal.} \mid \mathbf{x})$$

Explícitamente, para cada observación se evalúan las tres pérdidas esperadas:

- $R(\text{normal} \mid \mathbf{x}) = 0 \cdot \hat{P}(\text{normal}) + 4 \cdot \hat{P}(\text{desgaste}) + 8 \cdot \hat{P}(\text{sobrecal.})$
- $R(\text{desgaste} \mid \mathbf{x}) = 1 \cdot \hat{P}(\text{normal}) + 0 \cdot \hat{P}(\text{desgaste}) + 3 \cdot \hat{P}(\text{sobrecal.})$
- $R(\text{sobrecal.} \mid \mathbf{x}) = 2 \cdot \hat{P}(\text{normal}) + 2 \cdot \hat{P}(\text{desgaste}) + 0 \cdot \hat{P}(\text{sobrecal.})$

La **Tabla 7** resume la comparación cuantitativa y la matriz de transición de clasificaciones entre ambas reglas de decisión sobre las 225 muestras de prueba.

**Tabla 7.** Comparación de desempeño económico y matriz de transición entre la regla de máxima probabilidad posterior y la regla de mínima pérdida esperada en prueba (225).

| Métrica / Transición de Clasificación                                                    | Máxima Probabilidad Posterior | Mínima Pérdida Esperada | Variación / Detalle            |
| ---------------------------------------------------------------------------------------- | ----------------------------- | ----------------------- | ------------------------------ |
| **Pérdida total acumulada en prueba**                                                    | 197 unidades                  | 149 unidades            | -48 unidades (-24.37%)         |
| **Pérdida media observada por inspección**                                               | 0.8756                        | 0.6622                  | -0.2134 por muestra            |
| **Clasificaciones que cambian de decisión**                                              | —                             | —                       | 68 / 225 (30.22%)              |
| _Normal_ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo)    | 131 asignaciones              | 65 / 61 / 5             | 66 reclasificadas a falla      |
| _Desgaste_ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo)  | 60 asignaciones               | 0 / 58 / 2              | 2 escaladas a _sobrecal._      |
| _Sobrecal._ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo) | 34 asignaciones               | 0 / 0 / 34              | 0 modificadas (100% retenidas) |

El contraste de ambas reglas demuestra que **el criterio de mayor probabilidad posterior no coincide con el criterio de menor costo esperado** cuando la matriz de pérdidas es asimétrica:

- La regla de máxima probabilidad posterior es equivalente a minimizar el riesgo esperado únicamente bajo una función de pérdida simétrica $0\text{–}1$ ($C_{ka} = 1$ para todo $k \neq a$), cuando omitir una falla cuesta $4$ o $8$ veces más que emitir una falsa alarma preventiva de desgaste ($C_{\text{normal},\text{desgaste}} = 1$), basta con que $\hat{P}(\text{desgaste} \mid \mathbf{x}) > 0.20$ (en ausencia de sobrecalentamiento) para que $R(\text{desgaste} \mid \mathbf{x}) < R(\text{normal} \mid \mathbf{x})$
- Como consecuencia, en el conjunto de prueba cambian **68 de las 225 decisiones (30.22%)**, específicamente, 61 muestras cuya clase más probable era _normal_ se reasignan preventivamente a _desgaste_ y 5 a _sobrecalentamiento_, mientras que 2 muestras de _desgaste_ se escalan a _sobrecalentamiento_, ninguna muestra clasificada como anómala por máxima probabilidad es degradada a _normal_, este desplazamiento preventivo reduce la pérdida media observada en prueba en un 24.37% (de 0.8756 a 0.6622 unidades por inspección)
- **Distinción frente a inferencia causal**: Esta reducción de costo cuantifica exclusivamente la mejora en la calidad de **asignación diagnóstica** bajo una tabla de penalizaciones relativa predefinida, **no demuestra un efecto causal de las inspecciones** sobre la salud física del equipo, para establecer si intervenir un equipo reduce efectivamente su tasa futura de fallas o extiende su vida útil, se requeriría un diseño experimental aleatorio (A/B) o un estudio cuasi-experimental longitudinal que mida resultados post-intervención

## Conclusión

El estudio demuestra que las seis variables de monitoreo físico permiten diferenciar perfiles operacionales de _normal_, _desgaste_ y _sobrecalentamiento_, aunque con regiones de transición continua que impiden una separación geométrica perfecta mediante métodos puramente no supervisados. La exploración paramétrica evidenció que las clases exhiben correlaciones entre sensores y varianzas heterogéneas marcadas, invalidando los supuestos de independencia condicional de Naive Bayes y homocedasticidad de LDA.

En respuesta al objetivo del estudio, se recomienda adoptar operacionalmente el clasificador **Análisis Discriminante Cuadrático (QDA) sin PCA y sin regularización ($\text{reg\_param} = 0.0$)** acoplado a la **regla de decisión de mínima pérdida esperada**. Esta decisión está respaldada por tres pilares de evidencia empírica:

- **Superioridad discriminativa y probabilística**: QDA obtuvo el mayor F1-macro promedio en validación cruzada ($0.7586 \pm 0.0305$), el mejor _log-loss_ promedio ($0.5712 \pm 0.0382$) con la menor variabilidad entre pliegues, y confirmó su generalización en el conjunto de prueba aislado ($\text{F1-macro} = 0.7609$, $\text{log-loss} = 0.5990$)
- **Calibración esencial para decisiones basadas en riesgo**: Dado que la regla de mínima pérdida esperada depende linealmente de las probabilidades posteriores $\hat{P}(Y = k \mid \mathbf{x})$, la superior calibración probabilística de QDA garantiza estimaciones de riesgo esperado más fiables que las de modelos mal calibrados como GNB
- **Impacto operacional directo**: La integración de QDA con la matriz de costos de la empresa reduce la pérdida media por inspección en prueba en un 24.37% (0.6622 frente a 0.8756), protegiendo al sistema frente a falsos negativos de alto impacto en _desgaste_ y _sobrecalentamiento_

## Discusión

### Supuestos del Modelo y Limitaciones de los Datos

La validez de QDA descansa en el supuesto de normalidad multivariada condicional $X \mid (Y = k) \sim \mathcal{N}_6(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ dentro de cada estado operacional y en la disponibilidad de suficientes observaciones por clase para estimar con estabilidad los $6 + \frac{6 \times 7}{2} = 27$ parámetros de media y covarianza de cada estado (81 parámetros en total). Aunque en la muestra de desarrollo (675, con al menos 135 muestras en la clase minoritaria _sobrecalentamiento_) la estimación sin regularización ($\text{reg\_param} = 0.0$) resultó óptima, la presencia de valores atípicos extremos o colas pesadas en sensores reales podría distorsionar las matrices $\hat{\boldsymbol{\Sigma}}_k$ si no se implementan controles de calidad de entrada.

Asimismo, el conjunto de datos presenta tres limitaciones intrínsecas que restringen su alcance interpretativo:

- **Naturaleza sintética y ausencia de validación industrial**: Las 900 observaciones son sintéticas y sus etiquetas históricas no constituyen diagnósticos mecánicos validados en campo mediante desmontaje o análisis tribológico certificado, por lo que los umbrales numéricos aprendidos no deben extrapolarse directamente a plantas reales sin recalibración local
- **Estructura transversal independiente**: Cada fila representa una inspección estática aislada, omitiendo la evolución temporal, la historia acumulada de operación, el historial de mantenimientos previos y las condiciones ambientales o de carga nominal de cada máquina
- **Costos relativos hipotéticos y naturaleza asociativa**: La matriz de costos utilizada refleja ponderaciones relativas de error de clasificación y no costos monetarios auditados de parada no programada, repuestos u horas-hombre. Además, todas las relaciones identificadas son asociaciones estadísticas predictivas y no permiten inferir relaciones causales de intervención

### Condiciones para el Despliegue Operacional

Para utilizar el modelo propuesto de forma segura y efectiva en la priorización de inspecciones industriales, se establecen cuatro condiciones operacionales:

- **Uso como sistema de apoyo al triaje, no como reemplazo del juicio experto**: El modelo debe operar como filtro de priorización de órdenes de trabajo, dirigiendo a los técnicos hacia equipos con mayor riesgo esperado, pero dejando el diagnóstico definitivo y la orden de detención en manos del personal de confiabilidad
- **Alineación periódica de la matriz de costos con ingeniería y finanzas**: La tasa de reclasificación preventiva (30.22% de cambios hacia alertas de falla) incrementa la carga de inspecciones de campo, por ello, la gerencia de mantenimiento debe calibrar periódicamente los coeficientes $C_{ka}$ según la capacidad real de cuadrillas disponibles y el costo efectivo de indisponibilidad de cada línea crítica
- **Monitoreo continuo de calibración y deriva de datos (_data drift_)**: Dado que la regla de mínima pérdida esperada es altamente sensible a las probabilidades posteriores, se debe auditar periódicamente la distribución de las mediciones entrantes, la tasa de alertas emitidas y el _log-loss_ contra diagnósticos confirmados en terreno, reentrenando el modelo si cambian los regímenes operativos o la calibración de los sensores
- **Incorporación futura de contexto operacional y longitudinal**: En fases posteriores se recomienda integrar metadatos del equipo (antigüedad, carga, tipo de activo) y series temporales de mediciones consecutivas para capturar tasas de cambio ($\Delta T / \Delta t$, tendencias de vibración) que mejoren la discriminación entre desgaste incipiente y operación normal
