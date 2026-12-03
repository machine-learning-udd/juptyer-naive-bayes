# Informe Técnico

## Resumen Ejecutivo

Este estudio diagnostica y prioriza inspecciones de mantenimiento preventivo en equipos industriales utilizando seis variables físico-operacionales: temperatura ($^\circ\text{C}$), velocidad de vibración ($\text{mm/s}$), ruido ultrasónico ($\text{u.a.}$), presión ($\text{bar}$), corriente eléctrica ($\text{A}$) y partículas ($\text{ppm}$), registradas en 900 inspecciones independientes clasificadas como _normal_, _desgaste_ y _sobrecalentamiento_. Mediante una partición estratificada ($\text{semilla} = 42$), se destinó el 75% de los registros (675) a desarrollo y el 25% (225) a prueba aislada.

El análisis no supervisado mostró que se requieren cinco componentes principales para capturar al menos el 90% de la varianza ($\approx 97.5\%$), evidenciando colinealidad entre variables mecánicas (vibración y ultrasonido) y ortogonalidad frente a los ejes térmico-eléctrico y de presión-contaminación. En clustering (_K-means_ y _jerárquico aglomerativo_), el coeficiente de Silueta favoreció $k = 2$ ($\text{Silueta} = 0.2723$ para enlace _Ward_) y el criterio del codo, $k = 4$, confirmando que los grupos geométricos no equivalen directamente a las tres clases por el solapamiento continuo entre operación normal y fallas incipientes.

En aprendizaje supervisado, las correlaciones intra-clase y la marcada heterocedasticidad entre estados invalidaron la independencia condicional de _Gaussian Naive Bayes_ y la homocedasticidad de _LDA_. Mediante validación cruzada estratificada de 5 particiones (_GridSearchCV_ con _pipelines_), el **Análisis Discriminante Cuadrático (QDA)** sin PCA y sin regularización ($\text{reg}_\text{param} = 0.0$) obtuvo el mejor desempeño global (**F1-macro = $0.7586 \pm 0.0305$** y **log-loss = ($0.5712 \pm 0.0382$)**), confirmando su generalización en prueba (**F1-macro = 76.09%**, **log-loss = 59.9%**).

Al integrar la matriz de costos asimétricos de la empresa, la regla de **mínima pérdida esperada** modificó el 30.22% de las asignaciones (68/225) respecto a la máxima probabilidad posterior, desplazando casos limítrofes hacia alertas preventivas y reduciendo la pérdida total de 197 a 149 unidades (pérdida media de **0.8756 a 0.6622**, -24.37%). Se recomienda desplegar **QDA calibrado acoplado a la regla de decisión de mínima pérdida esperada** para priorización de órdenes de trabajo, sujeto a monitoreo de deriva de datos (_data drift_) y validación en campo.

## Introducción

El mantenimiento predictivo industrial requiere aprovechar desviaciones en sensores físicos para anticipar deterioros mecánicos o térmicos. Sin embargo, dado que omitir un sobrecalentamiento severo es mucho más costoso que programar una revisión preventiva innecesaria, el diagnóstico debe distinguir entre modos de falla y ponderar el riesgo de cada error.

El objetivo del estudio es integrar métodos no supervisados y supervisados para comprender la estructura de las mediciones, validar supuestos estadísticos, seleccionar el mejor clasificador y optimizar la priorización de inspecciones bajo costos asimétricos, respondiendo a cinco preguntas:

- **Estructura latente y agrupamiento (Sección A)**: ¿Existen perfiles operacionales diferenciados sin supervisión y cuánto coinciden con las etiquetas reales?
- **Supuestos y fronteras de decisión (Sección B)**: ¿Cómo difieren las covarianzas por clase, qué separa a PCA de LDA y qué información se pierde al binarizar las anomalías?
- **Modelamiento multinomial y calibración (Sección C)**: ¿Cómo se formula la regresión logística multiclase, qué revelan sus contrastes y por qué sus probabilidades agregadas difieren del modelo binario?
- **Validación rigurosa y selección (Sección D)**: ¿Qué clasificador (con o sin PCA) maximiza el equilibrio entre _F1-macro_ y _log-loss_ en validación cruzada y prueba?
- **Toma de decisiones bajo riesgo (Sección E)**: ¿Cuánto reduce los costos la regla de mínima pérdida esperada frente a la máxima probabilidad posterior?

## Metodología

### Descripción de los Datos y Protocolo de Partición

El conjunto de datos `Tarea_ML_Monitoreo_Equipos.csv` contiene 900 observaciones sintéticas independientes con un identificador excluido (`id_muestra`), 6 predictores continuos (`temperatura_c`, `vibracion_mm_s`, `ruido_ultrasonico_ua`, `presion_bar`, `corriente_a`, `particulas_ppm`) y la respuesta `estado` (_normal_: 49.78%, _desgaste_: 30.22%, _sobrecalentamiento_: 20%). Para evitar fuga de datos (_data leakage_), se realizó una partición aleatoria estratificada ($\text{semilla} = 42$) en **desarrollo** ($n_{\text{dev}} = 675$, 75%) para exploración, ajuste y selección, y **prueba** ($n_{\text{test}} = 225$, 25%, con 112, 68 y 45 muestras por clase) reservada para una única evaluación final.

### Preprocesamiento y Aprendizaje No Supervisado

Los predictores se estandarizaron exclusivamente con estadísticas de desarrollo mediante $Z_{ij} = (X_{ij} - \mu_j)/\sigma_j$ Sobre los datos estandarizados se aplicó **PCA** reteniendo componentes hasta superar el 90% de varianza explicada acumulada, y en dicho subespacio se evaluaron dos métodos de clustering para $k \in \{2, 3, 4, 5, 6\}$ sin usar `estado`:

- **K-means**: 10 inicializaciones (`n_init = 10`, $\text{semilla} = 42$), evaluando la inercia intra-cluster (_WCSS_, criterio del codo por distancia máxima a la secante) y coeficiente de Silueta
- **Clustering Jerárquico Aglomerativo**: Distancia euclidiana con enlaces _Ward_ y _Complete_, comparando dendrogramas, inercia, Silueta, Calinski-Harabasz y estabilidad mediante Índice Rand Ajustado promedio (_Mean ARI_)

### Clasificadores Generativos y Discriminativos

En desarrollo se ajustaron cuatro familias de clasificadores sobre los predictores estandarizados:

- **Gaussian Naive Bayes (GNB)**: Asume normalidad e independencia condicional entre sensores dado el estado ($P(X \mid Y = k) = \prod_{j=1}^{6} \mathcal{N}(X_j \mid \mu_{kj}, \sigma_{kj}^2)$)
- **Análisis Discriminante Lineal (LDA)**: Permite correlaciones intra-clase pero impone covarianza común $\boldsymbol{\Sigma}_1 = \boldsymbol{\Sigma}_2 = \boldsymbol{\Sigma}_3 = \boldsymbol{\Sigma}$, generando fronteras lineales y hasta $K - 1 = 2$ ejes discriminantes
- **Análisis Discriminante Cuadrático (QDA)**: Estima una matriz de covarianza propia $\boldsymbol{\Sigma}_k$ por estado, generando fronteras cuadráticas
- **Regresión Logística (Binaria y Multinomial)**: Modela directamente las probabilidades posteriores sin asumir normalidad, la versión binaria (_normal_ vs _anómalo_) permitió evaluar razones de chances globales y el efecto de agrupar fallas

### Formulación Matemática de la Regresión Logística Multinomial

Tomando $k_{\text{ref}} = \text{normal}$ como referencia ($\beta_{0,\text{normal}} = 0, \boldsymbol{\beta}_{\text{normal}} = \mathbf{0}$, equivalente a contrastes invariantes bajo restricción simétrica $\sum_{k=1}^3 \boldsymbol{\beta}_k = \mathbf{0}$), se definen $K - 1 = 2$ funciones logit lineales:

$$
\eta_k(\mathbf{x}) = \ln \left( \frac{P(Y = k \mid \mathbf{x})}{P(Y = \text{normal} \mid \mathbf{x})} \right) = \beta_{0k} + \mathbf{x}^\top \boldsymbol{\beta}_k, \quad k \in \{\text{desgaste}, \text{sobrecalentamiento}\}
$$

Mediante la función **softmax**, las probabilidades posteriores son:

$$
P(Y = k \mid \mathbf{x}) = \frac{\exp(\beta_{0k} + \mathbf{x}^\top \boldsymbol{\beta}_k)}{1 + \sum_{m \neq \text{normal}} \exp(\beta_{0m} + \mathbf{x}^\top \boldsymbol{\beta}_m)}, \quad P(Y = \text{normal} \mid \mathbf{x}) = \frac{1}{1 + \sum_{m \neq \text{normal}} \exp(\beta_{0m} + \mathbf{x}^\top \boldsymbol{\beta}_m)}
$$

Al ser cada numerador estrictamente positivo y el denominador común su suma exacta, se cumple $P(Y = k \mid \mathbf{x}) \in (0, 1)$ y $\sum_{k=1}^{3} P(Y = k \mid \mathbf{x}) = 1$. Maximizar la log-verosimilitud multinomial $\mathcal{L}(\boldsymbol{\Theta}) = \prod_{i=1}^{n} \prod_{k=1}^{3} P(Y = k \mid \mathbf{x}_i)^{y_{ik}}$ con penalización $L_2$ equivale a minimizar la entropía cruzada multiclase (_log-loss_):

$$
J(\boldsymbol{\Theta}) = -\frac{1}{n} \sum_{i=1}^{n} \sum_{k=1}^{3} y_{ik} \ln \hat{P}(Y = k \mid \mathbf{x}_i) + \frac{1}{2C} \sum_{k=1}^{3} \|\boldsymbol{\beta}_k\|_2^2
$$

### Protocolo de Validación Cruzada y Reglas de Decisión

Los cuatro clasificadores multiclase se compararon en desarrollo mediante **validación cruzada estratificada de 5 folds** (`StratifiedKFold`, mezcla con $\text{semilla} = 42$). encapsulando `StandardScaler` (y `PCA` en la segunda etapa) dentro de un `Pipeline`. Se usó `GridSearchCV` con `refit = "f1"` (**F1-macro**) y **log-loss** como métrica complementaria sobre las siguientes grillas:

- **GNB**: $\text{var}_\text{smoothing} \in \{10^{-12}, 10^{-11}, \dots, 10^{-1}\}$ (12 valores logarítmicos)
- **LDA**: `solver = "svd"` y `solver` $\in \{\text{"lsqr"}, \text{"eigen"}\}$ con `shrinkage` $\in \{\text{None}, \text{"auto"}, 0.1, 0.3, 0.5, 0.7, 0.9\}$
- **QDA**: $\text{reg}_\text{param} \in \{0.0, 0.1, \dots, 1.0\}$ (11 valores)
- **Regresión Logística Multinomial**: $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 10^{0}, 10^{1}, 10^{2}, 10^{3}\}$

En prueba, se comparó la regla de máxima probabilidad posterior $a_{\text{MAP}}(\mathbf{x}) = \arg\max_{a} \hat{P}(Y = a \mid \mathbf{x})$ frente a la de **mínima pérdida esperada** $a_{\text{minR}}(\mathbf{x}) = \arg\min_{a} R(a \mid \mathbf{x})$, donde $R(a \mid \mathbf{x}) = \sum_{k=1}^{3} C_{ka} \hat{P}(Y = k \mid \mathbf{x})$.

## Resultados

### Sección A: Análisis de Componentes Principales y Clustering No Supervisado

En desarrollo ($n = 675$), PC1 y PC2 explican el 41.5% y 22.2% de la varianza (63.7% acumulado), necesitándose **5 componentes** ($\approx 97.5\%$) para superar el umbral del 90% (con 4 se alcanza $\approx 89.7\%$).

**Tabla 1**. Cargas factoriales de las variables estandarizadas en las cinco primeras componentes principales ($n = 675$).

| Variable (escala estandarizada $Z$)    | PC1 ($\approx 41.5\%$) | PC2 ($\approx 22.2\%$) | PC3 ($\approx 16.3\%$) | PC4 ($\approx 10.4\%$) | PC5 ($\approx 7.2\%$) |
| -------------------------------------- | ---------------------- | ---------------------- | ---------------------- | ---------------------- | --------------------- |
| `temperatura_c` ($^\circ\text{C}$)     | -0.30                  | 0.67                   | -0.14                  | -0.25                  | 0.59                  |
| `vibracion_mm_s` ($\text{mm/s}$)       | -0.52                  | -0.28                  | -0.27                  | 0.04                   | 0.14                  |
| `ruido_ultrasonico_ua` ($\text{u.a.}$) | -0.51                  | -0.29                  | -0.28                  | 0.05                   | 0.14                  |
| `presion_bar` ($\text{bar}$)           | 0.43                   | -0.05                  | -0.50                  | 0.67                   | 0.34                  |
| `corriente_a` ($\text{A}$)             | -0.37                  | 0.56                   | 0.11                   | 0.68                   | -0.24                 |
| `particulas_ppm` ($\text{ppm}$)        | -0.23                  | -0.27                  | 0.76                   | 0.16                   | 0.67                  |

Las cargas factoriales identifican tres ejes físicos:

- **PC1 (Severidad mecánica y presión)**: Opone `vibracion_mm_s` (-0.52) y `ruido_ultrasonico_ua` (-0.51) frente a `presion_bar` (0.43), separando operación normal de estados alterados
- **PC2 (Eje térmico-eléctrico)**: Dominada por `temperatura_c` (0.67) y `corriente_a` (0.56), diferenciando _sobrecalentamiento_ de _desgaste_ en el plano PC1–PC2, aunque con una zona central solapada
- **PC3 a PC5 (Contaminación y acoplamientos residuales)**: PC3 captura `particulas_ppm` (0.76) frente a `presion_bar` (-0.50), mientras que PC4 y PC5 recogen variaciones residuales de corriente, presión y temperatura

Al evaluar _K-means_ y _clustering jerárquico aglomerativo_ en las 5 PCs ($k \in \{2, \dots, 6\}$), la **Silueta** alcanzó su máximo en **$k = 2$** (0.2723 con enlace _Ward_, 0.2718 con _K-means_), mientras el **codo** de inercia señaló **$k = 4$** en ambos algoritmos (el enlace _Complete_ fue consistentemente inferior a _Ward_).

**Tabla 2**. Comparación de las particiones candidatas de _clustering_ en el subespacio PCA (5 componentes, conjunto de desarrollo $n = 675$).

| Modelo Candidato                 | Coeficiente de Silueta | Índice Calinski-Harabasz | Inercia Intra-Cluster (WCSS) | Estabilidad (_Mean ARI_) |
| -------------------------------- | ---------------------- | ------------------------ | ---------------------------- | ------------------------ |
| **Aglomerativo ($k = 2$, Ward)** | 0.2723                 | 222.45                   | 2887.27                      | 0.4681                   |
| **K-means ($k = 2$)**            | 0.2718                 | 279.99                   | 2712.91                      | 0.3659                   |
| **K-means ($k = 4$)**            | 0.2014                 | 213.57                   | 1965.17                      | 0.4358                   |
| **Aglomerativo ($k = 4$, Ward)** | 0.1815                 | 191.52                   | 2069.51                      | 0.4592                   |

Sin etiquetas, la Silueta y estabilidad (_Mean ARI_ = 0.4681) respaldan **$k = 2$ grupos** (operación estable vs anómala), mientras $k = 4$ subdivide en subregímenes internos. Al contrastar con `estado`, se confirma que **un _cluster_ no equivale necesariamente a una clase**:

- **Objetivo distinto**: El _clustering_ agrupa por densidad o varianza euclidiana global, mientras las clases responden a mecanismos físicos específicos de falla
- **Transición continua**: El deterioro gradual genera zonas intermedias continuas, así, $k = 2$ fusiona ambos tipos de falla y $k = 4$ fragmenta estados sin correspondencia biunívoca con las tres etiquetas

### Sección B: Ajuste, Supuestos y Proyecciones de Clasificadores Paramétricos

**Tabla 3**. Medias condicionales ($\hat{\mu}_{kj}$) y varianzas condicionales ($\hat{\sigma}_{kj}^2$) por estado operacional estimadas por _Gaussian Naive Bayes_ (variables estandarizadas, $n = 675$).

| Predictor ($Z$)        | Media _Normal_ | Var. _Normal_ | Media _Desgaste_ | Var. _Desgaste_ | Media _Sobrecalentamiento_ | Var. _Sobrecalentamiento_ |
| ---------------------- | -------------- | ------------- | ---------------- | --------------- | -------------------------- | ------------------------- |
| `temperatura_c`        | -0.27          | 0.55          | -0.33            | 0.72            | 0.95                       | 1.20                      |
| `vibracion_mm_s`       | -0.44          | 0.52          | 0.80             | 1.06            | 0.10                       | 0.68                      |
| `ruido_ultrasonico_ua` | -0.42          | 0.54          | 0.78             | 0.99            | 0.10                       | 0.72                      |
| `presion_bar`          | 0.25           | 0.68          | -0.23            | 1.05            | -0.27                      | 1.06                      |
| `corriente_a`          | -0.41          | 0.58          | 0.15             | 0.88            | 0.78                       | 1.14                      |
| `particulas_ppm`       | -0.33          | 0.67          | 0.64             | 1.12            | 0.14                       | 0.82                      |

De la Tabla 3 y las matrices de covarianza surgen tres hallazgos:

- **Perfiles físicos**: _Normal_ muestra alta presión ($+0.25\sigma$) y valores bajos en el resto, _desgaste_ eleva vibración ($+0.80\sigma$), ruido ($+0.78\sigma$) y partículas ($+0.64\sigma$), con temperatura baja ($-0.33\sigma$), _sobrecalentamiento_ eleva temperatura ($+0.95\sigma$) y corriente ($+0.78\sigma$)
- **Dependencia condicional (falla de GNB)**: La covarianza intra-clase muestra fuertes correlaciones (especialmente entre vibración y ruido ultrasónico), por lo que GNB duplica evidencia redundante y sobreconfía sus probabilidades
- **Heterocedasticidad (ventaja de QDA sobre LDA)**: Las varianzas en _normal_ son bajas ($\hat{\sigma}^2 \in [0.52, 0.68]$) pero casi se duplican en _desgaste_ y _sobrecalentamiento_ (hasta $1.20$), violando la igualdad de covarianzas de LDA y justificando las matrices $\hat{\boldsymbol{\Sigma}}_k$ de QDA

En las proyecciones 2D, **LDA (LD1 vs. LD2)** separa mucho mejor las clases que **PCA (PC1 vs. PC2)** porque maximiza la separación entre medias respecto a la dispersión intra-clase ($\frac{\mathbf{w}^\top \boldsymbol{\Sigma}_B \mathbf{w}}{\mathbf{w}^\top \boldsymbol{\Sigma}_W \mathbf{w}}$), mientras PCA solo maximiza varianza total sin etiquetas. Aun así, reducir a 2D pierde información discriminante de baja varianza (en PCA) o diferencias de curvatura de segundo orden $\boldsymbol{\Sigma}_k$ (en LDA).

En la **Regresión Logística Binaria** (_normal_ vs _anómalo_, intercepto $\beta_{0,\text{normal}} = -0.1410$), las razones de chances hacia anomalía ($\text{OR} = \exp(-\beta_{\text{normal}})$) por cada $+1\sigma$ indican:

- **`corriente_a` y `presion_bar`**: `corriente_a` ($\beta_{\text{anómalo}} = +0.9481$, $\text{OR} = 2.58$) multiplica por 2.58 las chances de anomalía, mientras `presion_bar` ($\beta_{\text{anómalo}} = -0.9514$, $\text{OR} = 0.39$) las reduce en 61.4% ($\text{OR}_{\text{normal}} = 2.59$)
- **Sensores mecánicos y térmicos**: `ruido_ultrasonico_ua` ($\text{OR} = 1.76$) y `vibracion_mm_s` ($\text{OR} = 1.65$) tienen efectos moderados, mientras `temperatura_c` ($\text{OR} = 1.35$) y `particulas_ppm` ($\text{OR} = 1.22$) se atenúan

### Sección C: Regresión Logística Multinomial y Comparación Probabilística

Con `normal` como clase de referencia ($C = 1.0$), los contrastes multinomiales recuperan la especificidad física:

- **_Desgaste_ vs _Normal_**: `vibracion_mm_s`, `ruido_ultrasonico_ua` y `particulas_ppm` superan $\text{OR} > 2.0$ por cada $+1\sigma$, mientras `presion_bar` presenta $\text{OR} < 0.40$
- **_Sobrecalentamiento_ vs _Normal_**: `temperatura_c` y `corriente_a` dominan con $\text{OR} > 3.0$ por cada $+1\sigma$, manteniendo `presion_bar` un efecto protector ($\text{OR} < 0.40$)

**Tabla 4**. Probabilidades posteriores multiclase y probabilidad agregada de anomalía frente al modelo binario en tres muestras de desarrollo.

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

- **Comparación entre modelos**: En `M0450` todos aciertan con $\ge 97.9\%$, en `M0400` QDA otorga la mayor certeza correcta (82.70%) por captar la baja varianza de _normal_, en `M0676` (caso atípico), QDA asigna mayor probabilidad al estado real sobrecalentamiento (12.24%) que los modelos lineales o GNB
- **Divergencia entre $\hat{P}_{\text{multi}}(\text{anómalo})$ y $\hat{P}_{\text{bin}}(\text{anómalo})$**: No coinciden porque provienen de verosimilitudes y formas funcionales distintas: la suma _softmax_ $\frac{e^{\eta_1} + e^{\eta_2}}{1 + e^{\eta_1} + e^{\eta_2}}$ con dos vectores de parámetros independientes no equivale a un único hiperplano logístico $\frac{e^{\eta_{\text{bin}}}}{1 + e^{\eta_{\text{bin}}}}$, además, estas asociaciones observacionales no implican causalidad

### Sección D: Validación Cruzada, Efecto de PCA y Evaluación en Prueba

**Tabla 5**. Desempeño en validación cruzada estratificada (5 folds, desarrollo $n = 675$) antes y después de optimizar hiperparámetros y PCA.

| Clasificador        | F1-macro Inicial ($\mu \pm \sigma$) | Log-loss Inicial ($\mu \pm \sigma$) | F1-macro Optimizado Sin PCA | Log-loss Optimizado Sin PCA | Mejores Hiperparámetros (Sin PCA)       | F1-macro Optimizado Con PCA ($k^*$) | Log-loss Optimizado Con PCA |
| ------------------- | ----------------------------------- | ----------------------------------- | --------------------------- | --------------------------- | --------------------------------------- | ----------------------------------- | --------------------------- |
| **Gaussian NB**     | $0.7398 \pm 0.0355$                 | $0.7362 \pm 0.0816$                 | $0.7398 \pm 0.0355$         | $0.7362 \pm 0.0816$         | `var_smoothing = 1e-12`                 | $0.7471 \pm 0.0305$ ($k=4$)         | $0.6127$                    |
| **LDA**             | $0.7480 \pm 0.0315$                 | $0.6680 \pm 0.1025$                 | $0.7495 \pm 0.0314$         | $0.6694 \pm 0.1041$         | `solver = 'lsqr'`, `shrinkage = 'auto'` | $0.7566 \pm 0.0275$ ($k=5$)         | $0.6616$                    |
| **QDA**             | **$0.7586 \pm 0.0305$**             | **$0.5712 \pm 0.0382$**             | **$0.7586 \pm 0.0305$**     | **$0.5712 \pm 0.0382$**     | `reg_param = 0.0`                       | **$0.7586 \pm 0.0305$** ($k=6$)     | **$0.5712$**                |
| **Logística Mult**. | $0.7422 \pm 0.0179$                 | $0.6548 \pm 0.0737$                 | $0.7470 \pm 0.0216$         | $0.6518 \pm 0.0639$         | `C = 0.1` (sin PCA) / `1.0` (con PCA)   | $0.7510 \pm 0.0274$ ($k=4$)         | $0.6513$                    |

- **Efecto de PCA**: Mejora a **GNB** ($\Delta\text{F1} = +0.0073$, $\Delta\text{Log-loss} = -0.1235$ con $k = 4$) al descorrelacionar los sensores, y aporta mejoras leves en **LDA** ($0.7566$, $k = 5$, `shrinkage = 0.1`) y **Logística Multinomial** (0.7510, $k = 4$). **QDA** elige $k = 6$ (rotación sin truncamiento), manteniendo idéntico desempeño por invarianza rotacional de sus matrices $\hat{\boldsymbol{\Sigma}}_k$
- **Selección del ganador**: Se elige **QDA** (sin **PCA**, `reg_param = 0.0`) por liderar simultáneamente el **F1-macro** (0.7586) y el **log-loss** (0.5712) con la menor variabilidad entre pliegues ($\pm 0.0382$), modelando adecuadamente las covarianzas heterogéneas sin sobreajuste ni complejidad innecesaria
- **Evaluación única en prueba ($n = 225$)**: QDA obtuvo **F1-macro = 76.09%** y **log-loss = 59.90%**, en estrecha concordancia con la validación cruzada

**Tabla 6**. Matriz de confusión de **QDA** (`reg_param = 0.0`) bajo máxima probabilidad posterior en prueba ($n = 225$).

| Estado Real \ Estado Predicho  | Predicho: _Normal_ | Predicho: _Desgaste_ | Predicho: _Sobrecalentamiento_ | Total Real | Sensibilidad (_Recall_) |
| ------------------------------ | ------------------ | -------------------- | ------------------------------ | ---------- | ----------------------- |
| **Real: _Normal_**             | 102                | 7                    | 3                              | 112        | 91.07%                  |
| **Real: _Desgaste_**           | 18                 | 47                   | 3                              | 68         | 69.12%                  |
| **Real: _Sobrecalentamiento_** | 11                 | 6                    | 28                             | 45         | 62.22%                  |
| **Total Predicho**             | 131                | 60                   | 34                             | 225        | —                       |

Aunque _normal_ alcanza 91.07% de sensibilidad, 18 casos de _desgaste_ y 11 de _sobrecalentamiento_ se clasifican como _normal_ (costos de 4 y 8), justificando la decisión basada en riesgo.

### Sección E: Comparación de Reglas de Decisión y Análisis de Costos

Para cada observación de prueba se evalúa el riesgo esperado $R(a \mid \mathbf{x}) = \sum_{k=1}^{3} C_{ka}\hat{P}(Y = k \mid \mathbf{x})$:

- $R(\text{normal} \mid \mathbf{x}) = 0 \hat{P}(\text{normal}) + 4 \hat{P}(\text{desgaste}) + 8 \hat{P}(\text{sobrecal.})$
- $R(\text{desgaste} \mid \mathbf{x}) = 1 \hat{P}(\text{normal}) + 0 \hat{P}(\text{desgaste}) + 3 \hat{P}(\text{sobrecal.})$
- $R(\text{sobrecal.} \mid \mathbf{x}) = 2 \hat{P}(\text{normal}) + 2 \hat{P}(\text{desgaste}) + 0 \hat{P}(\text{sobrecal.})$

**Tabla 7**. Desempeño económico y matriz de transición entre reglas de decisión en prueba ($n = 225$).

| Métrica / Transición de Clasificación                                                    | Máxima Probabilidad Posterior | Mínima Pérdida Esperada | Variación / Detalle            |
| ---------------------------------------------------------------------------------------- | ----------------------------- | ----------------------- | ------------------------------ |
| **Pérdida total acumulada en prueba**                                                    | 197 unidades                  | 149 unidades            | -48 unidades (-24.37%)         |
| **Pérdida media observada por inspección**                                               | 0.8756                        | 0.6622                  | -0.2134 por muestra            |
| **Clasificaciones que cambian de decisión**                                              | —                             | —                       | 68 / 225 (30.22%)              |
| _Normal_ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo)    | 131 asignaciones              | 65 / 61 / 5             | 66 reclasificadas a falla      |
| _Desgaste_ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo)  | 60 asignaciones               | 0 / 58 / 2              | 2 escaladas a _sobrecal._      |
| _Sobrecal._ (Máx. Prob.) $\rightarrow$ _Normal_ / _Desgaste_ / _Sobrecal._ (Mín. Riesgo) | 34 asignaciones               | 0 / 0 / 34              | 0 modificadas (100% retenidas) |

- **Asimetría de reglas**: La máxima probabilidad posterior equivale a pérdida $0\text{–}1$ simétrica, bajo los costos asimétricos dados, basta $\hat{P}(\text{desgaste} \mid \mathbf{x}) > 0.20$ para preferir alertar _desgaste_ antes que _normal_
- **Impacto en prueba**: Cambian 68 de 225 decisiones (30.22%) (61 _normal_ pasan a _desgaste_, 5 a _sobrecalentamiento_ y 2 _desgaste_ escalan a _sobrecalentamiento_) reduciendo la pérdida media en 24.37% ($0.8756 \to 0.6622$)
- **No causalidad**: Este ahorro mide una mejor asignación diagnóstica bajo costos relativos predefinidos, **no demuestra un efecto causal de las inspecciones** sobre la prevención física de fallas (lo cual exigiría un experimento A/B o estudio longitudinal)

## Conclusión

Las 6 variables diferencian perfiles operacionales, aunque con solapamientos continuos y covarianzas heterogéneas que invalidan Naive Bayes y LDA. Se recomienda implementar operacionalmente **QDA sin PCA (`reg_param = 0.0`) acoplado a la regla de mínima pérdida esperada**, respaldado por:

- **Superioridad estadística**: Mejor F1-macro ($0.7586 \pm 0.0305$) y menor log-loss ($0.5712 \pm 0.0382$) en validación cruzada, ratificados en prueba ($\text{F1-macro} = 76.09\%$, $\text{log-loss} = 59.90\%$)
- **Calibración probabilística**: La estabilidad y precisión de $\hat{P}(Y = k \mid \mathbf{x})$ en QDA sustenta estimaciones fiables del riesgo esperado
- **Reducción de pérdida esperada**: Disminuye en **24.37%** el costo medio por inspección en prueba (0.6622 vs 0.8756), mitigando falsos negativos críticos

## Discusión

### Supuestos del Modelo y Limitaciones de los Datos

QDA asume normalidad multivariada condicional $X \mid (Y = k) \sim \mathcal{N}_6(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ y requiere muestras suficientes para estimar 27 parámetros por clase (81 en total), aunque `reg_param = 0.0` funcionó óptimamente aquí, valores atípicos extremos en planta podrían distorsionar $\hat{\boldsymbol{\Sigma}}_k$. Además, los datos presentan tres limitaciones:

- **Datos sintéticos sin validación de campo**: Las 900 observaciones no provienen de diagnósticos mecánicos validados, exigiendo recalibración local antes de operar en planta
- **Corte transversal independiente**: Se omite la evolución temporal, historial de mantenimiento y régimen de carga de cada activo
- **Costos hipotéticos y carácter asociativo**: Los costos son ponderaciones relativas de error y las relaciones son puramente predictivas, no causales

### Condiciones para el Despliegue Operacional

Para utilizar el sistema en operación industrial se recomienda:

- **Apoyo al triaje humano**: Emplear las alertas para priorizar órdenes de trabajo, manteniendo la decisión de detención en manos de confiabilidad
- **Calibración periódica de costos y capacidad**: Ajustar $C_{ka}$ según la disponibilidad real de cuadrillas, dado que la regla preventiva aumenta las alertas de falla
- **Monitoreo de calibración y _data drift_**: Auditar continuamente la distribución de sensores y el _log-loss_ frente a hallazgos reales en terreno
- **Incorporación de series temporales**: Integrar metadatos del equipo y tendencias temporales ($\Delta T/\Delta t$, evolución de vibración) en futuras iteraciones

## Anexos

- [Repositorio](https://github.com/machine-learning-udd/juptyer-naive-bayes)
- [Notebook Jupyter](/Tarea%203.ipynb)
- [Datos CSV](/Tarea_ML_Monitoreo_Equipos.csv)
