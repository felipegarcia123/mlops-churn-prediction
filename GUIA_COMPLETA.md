# Guia Completa para Novatos: MLOps Churn Prediction

## Que es este proyecto?

Imagina que trabajas en una empresa de telecomunicaciones (como Movistar, AT&T, etc.).
Cada mes, algunos clientes se van a la competencia. A eso se le llama **churn** (abandono).

**Perder un cliente es caro.** Es mucho mas barato retener uno existente que conseguir uno nuevo.

Este proyecto hace lo siguiente:
1. Toma datos historicos de clientes (si se fueron o no)
2. Entrena un modelo de Machine Learning para **predecir** quien se va a ir
3. Pone ese modelo disponible como una API para que cualquier sistema lo consulte
4. Monitorea que el modelo siga funcionando bien con el tiempo

Todo esto siguiendo practicas de **MLOps** (la union de Machine Learning + DevOps).

---

## Que es MLOps y por que importa?

En muchos cursos de ML te ensenan a entrenar un modelo en un Jupyter notebook y listo.
Pero en la vida real eso no sirve. Necesitas:

- Que el modelo corra **automaticamente**, no a mano
- Que puedas **rastrear** que version del modelo estas usando
- Que puedas **servir** predicciones a otras aplicaciones
- Que sepas **cuando el modelo deja de funcionar bien**
- Que todo tenga **tests** para no romper cosas

MLOps resuelve todo eso. Es como DevOps pero para modelos de ML.

---

## Estructura del Proyecto (Archivo por Archivo)

Vamos a recorrer cada carpeta y archivo explicando que hace y por que existe.

```
mlops-churn-prediction/
```

### Archivos raiz (los que estan sueltos)

```
pyproject.toml          --> La "receta" del proyecto
Makefile                --> Atajos para comandos largos
dvc.yaml                --> El pipeline de datos reproducible
docker-compose.yml      --> Levanta todos los servicios con un comando
.gitignore              --> Que archivos NO subir a git
.env.example            --> Plantilla de variables de entorno
.pre-commit-config.yaml --> Revisa tu codigo antes de cada commit
README.md               --> Descripcion rapida del proyecto
```

#### pyproject.toml - La receta del proyecto

Piensa en este archivo como la lista de ingredientes de una receta de cocina.
Le dice a Python:
- Como se llama el proyecto (`churn-prediction`)
- Que version de Python necesita (`>=3.12`)
- Que librerias necesita (pandas, scikit-learn, fastapi, etc.)
- Como configurar las herramientas de calidad de codigo (ruff, mypy, pytest)

```
# Cuando haces esto:
pip install -e ".[dev]"

# Python lee pyproject.toml y instala TODO lo necesario
```

**".[dev]"** significa: instala las dependencias normales Y las de desarrollo (pytest, ruff, etc.)

#### Makefile - Atajos utiles

En vez de escribir comandos largos, puedes escribir:

```bash
make test          # en vez de: pytest tests/ -v
make lint          # en vez de: ruff check src/ tests/
make train         # en vez de: python -m churn_prediction.models.train
make serve         # en vez de: uvicorn churn_prediction.serving.app:app ...
make docker-up     # en vez de: docker compose up -d
```

Es como tener alias para todo.

#### dvc.yaml - Pipeline reproducible

DVC (Data Version Control) es como git pero para datos y modelos (que son archivos grandes).
Este archivo define un pipeline de 3 pasos:

```
prepare  -->  train  -->  evaluate
```

Cuando ejecutas `dvc repro`, DVC:
1. Ve si los datos cambiaron desde la ultima vez
2. Solo re-ejecuta los pasos necesarios
3. Guarda los resultados versionados

Es como un Makefile pero inteligente: sabe que pasos saltar.

#### docker-compose.yml - Orquestacion de servicios

Define 4 servicios que corren en contenedores Docker:

```
mlflow    --> Servidor para rastrear experimentos (puerto 5000)
prefect   --> Servidor para orquestar pipelines (puerto 4200)
api       --> Nuestra API de prediccion (puerto 8000)
monitoring --> Servicio de monitoreo (solo cuando lo necesitas)
```

Con `docker compose up` levantas todo de una vez.

---

### Carpeta: configs/

```
configs/
  data/
    processing.yaml      --> Que columnas son numericas, categoricas, etc.
  model/
    xgboost.yaml          --> Hiperparametros para XGBoost
    lightgbm.yaml         --> Hiperparametros para LightGBM
    logistic_regression.yaml --> Hiperparametros para Regresion Logistica
  infrastructure/
    aws.yaml              --> Configuracion de AWS
```

**Por que archivos YAML separados?**

Porque asi puedes cambiar los hiperparametros SIN tocar el codigo.
Quieres probar `learning_rate: 0.05` en vez de `0.1`? Solo editas el YAML.

Ejemplo de `configs/model/xgboost.yaml`:
```yaml
model_type: xgboost
params:
  n_estimators: 200       # Cuantos arboles construir
  max_depth: 6            # Que tan profundo puede ser cada arbol
  learning_rate: 0.1      # Que tan rapido aprende (mas bajo = mas lento pero mas preciso)
  scale_pos_weight: 2.8   # Compensa que hay mas "No churn" que "Churn"
```

`scale_pos_weight: 2.8` es importante porque en nuestros datos hay ~73% que NO se van
y ~27% que SI. Sin esto, el modelo solo diria "nadie se va" y tendria 73% de accuracy
pero seria inutil.

---

### Carpeta: src/churn_prediction/

Este es el corazon del proyecto. Todo el codigo Python vive aqui.

```
src/churn_prediction/
  __init__.py         --> Marca esto como un paquete Python
  config.py           --> Configuracion centralizada
  data/               --> Todo lo relacionado con datos
  features/           --> Ingenieria de features
  models/             --> Entrenamiento y evaluacion
  pipelines/          --> Flujos orquestados (Prefect)
  serving/            --> API web (FastAPI)
  monitoring/         --> Deteccion de drift
  utils/              --> Utilidades compartidas
```

---

### config.py - Centro de configuracion

```python
class Settings(BaseSettings):
    mlflow_tracking_uri: str = "http://localhost:5000"
    raw_data_path: str = "data/raw/telco_churn.csv"
    # ... etc
```

**Que hace?** Carga configuracion de 2 fuentes:
1. Variables de entorno (`.env`)
2. Valores por defecto en el codigo

**Por que es util?** Porque en tu laptop usas `localhost:5000` pero en produccion
usas otra URL. No cambias el codigo, solo la variable de entorno.

**Pydantic BaseSettings** valida que los valores sean correctos. Si pones
`api_port: "hola"` en vez de un numero, te da error inmediato.

---

### data/ - El viaje de los datos

Los datos pasan por 3 etapas, como una fabrica:

```
  Dato crudo (CSV de Kaggle)
        |
        v
  [1. ingestion.py]  --> Lee el archivo CSV
        |
        v
  [2. validation.py] --> Verifica que el formato sea correcto
        |
        v
  [3. processing.py] --> Limpia, transforma y divide train/test
```

#### ingestion.py - Carga de datos

```python
def load_csv(path):
    df = pd.read_csv(path)
    return df
```

Simple: lee un CSV y lo devuelve como DataFrame. Tambien puede leer de S3 (Amazon).

#### validation.py - El guardian de calidad

Hace 2 cosas:

**1. Validacion de schema** - Verifica que esten TODAS las columnas esperadas:
```python
EXPECTED_COLUMNS = ["customerID", "gender", "tenure", ..., "Churn"]

# Si falta alguna columna -> ERROR
# Esto evita que uses datos incorrectos por accidente
```

**2. Reporte de calidad** - Cuenta duplicados, valores nulos, etc:
```python
report = {
    "total_rows": 7043,
    "duplicates": 0,
    "null_counts": {"TotalCharges": 11},  # 11 valores faltantes!
}
```

#### processing.py - La linea de produccion

Este es el archivo mas importante de la carpeta data. Hace:

**1. Limpiar datos:**
```python
# TotalCharges tiene espacios en blanco para clientes nuevos
# " " --> 0.0 (lo convertimos a numero)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

# La columna Churn tiene "Yes"/"No" --> la convertimos a 1/0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
```

**2. Construir un preprocessor con sklearn:**
```python
# Las columnas numericas se escalan (StandardScaler)
# Las columnas categoricas se codifican (OneHotEncoder)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), ["tenure", "MonthlyCharges", "TotalCharges"]),
    ("cat", OneHotEncoder(),  ["Contract", "InternetService", ...]),
])
```

**Por que escalar?** Porque `tenure` va de 0 a 72 y `TotalCharges` va de 0 a 8000.
Sin escalar, el modelo pensaria que TotalCharges es "mas importante" solo porque
sus numeros son mas grandes.

**Por que OneHotEncoder?** Porque una columna como `Contract` tiene valores como
"Month-to-month", "One year", "Two year". El modelo no entiende texto, asi que
la convertimos a 3 columnas de 0s y 1s:

```
Contract_Month-to-month | Contract_One year | Contract_Two year
         1              |        0          |        0
```

**3. Split estratificado:**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 80% train, 20% test
    stratify=y,            # Mantiene la misma proporcion de churn en ambos
    random_state=42,       # Siempre el mismo resultado (reproducibilidad)
)
```

`stratify=y` es clave. Si no lo usas, podria pasar que en test tengas 40% churn
y en train 20%. El modelo no aprenderia bien.

---

### features/ - Ingenieria de Features

```
features/
  engineering.py  --> Crea nuevas columnas derivadas
  selection.py    --> Selecciona las mas importantes
```

#### engineering.py - Crear features inteligentes

Los datos crudos no siempre son suficientes. A veces hay que crear columnas nuevas
que capturen informacion que el modelo no puede ver directamente.

```python
# 1. Cuanto paga por mes de antiguedad?
df["charge_per_month"] = df["TotalCharges"] / df["tenure"]
# Un cliente con tenure=1 y TotalCharges=100 paga 100/mes
# Un cliente con tenure=50 y TotalCharges=3000 paga 60/mes

# 2. Grupo de antiguedad (discretizar)
df["tenure_group"] = pd.cut(df["tenure"],
    bins=[0, 12, 24, 48, 72, inf],
    labels=["0-12", "13-24", "25-48", "49-72", "73+"])
# Esto ayuda al modelo a ver patrones: "clientes de 0-12 meses se van mas"

# 3. Cuantos servicios tiene contratados?
df["num_services"] = contar cuantos de estos tiene:
    PhoneService, OnlineSecurity, OnlineBackup,
    DeviceProtection, TechSupport, StreamingTV, StreamingMovies
# Mas servicios = mas "atado" al proveedor = menos probable que se vaya
```

**Por que importa?** Imagina que le das al modelo solo `tenure=6` y `MonthlyCharges=80`.
El modelo tiene que "descubrir" solo que 6 meses es poco. Pero si le das
`tenure_group="0-12"`, ya le estas diciendo "este cliente es nuevo".

#### selection.py - Quedarse con lo mejor

Usa **Mutual Information** para medir cuanto aporta cada feature:
```python
# Si una feature tiene mi_score < 0.01, no aporta nada --> la descartamos
# Esto reduce ruido y mejora el modelo
```

---

### models/ - Entrenamiento y Evaluacion

```
models/
  train.py     --> Entrena el modelo
  evaluate.py  --> Mide que tan bueno es
  predict.py   --> Genera predicciones
  registry.py  --> Administra versiones del modelo
```

#### train.py - El entrenador

Este archivo:
1. Lee los datos procesados (train.csv)
2. Lee la configuracion del modelo (xgboost.yaml)
3. Construye un **Pipeline** de sklearn
4. Entrena el modelo
5. Registra TODO en MLflow

```python
# El pipeline une preprocessor + modelo en un solo objeto
pipeline = Pipeline([
    ("preprocessor", preprocessor),  # Escalar + OneHot
    ("classifier", XGBClassifier(**params)),  # El modelo
])

# Entrenar
pipeline.fit(X_train, y_train)
```

**Que es un Pipeline?** Es como una cadena de montaje:
```
Datos crudos --> [Escalar] --> [OneHot] --> [XGBoost] --> Prediccion
```
Todo empaquetado en un solo objeto. Asi cuando quieras predecir en produccion,
no tienes que recordar todos los pasos — el pipeline lo hace todo automaticamente.

**MLflow tracking:**
```python
with mlflow.start_run(run_name="XGBoost Churn Classifier"):
    mlflow.log_params(params)      # Guarda los hiperparametros
    mlflow.log_metrics(metrics)    # Guarda accuracy, f1, etc.
    mlflow.log_artifact(model_path)  # Guarda el archivo del modelo
```

Cada vez que entrenas, MLflow guarda una "foto" completa del experimento.
Puedes ir a `localhost:5000` y ver un historial de todos tus entrenamientos,
comparar metricas, ver que parametros usaste, etc.

#### evaluate.py - El juez

Mide el rendimiento con varias metricas:

```
Accuracy  = De todos los clientes, cuantos predije correctamente?
Precision = De los que dije "se van", cuantos realmente se fueron?
Recall    = De los que realmente se fueron, cuantos detecte?
F1        = Balance entre precision y recall
ROC-AUC   = Que tan bien separa "se va" de "no se va" en general?
```

**Por que tantas metricas?**

Imagina que dices "NADIE se va a ir". Tu accuracy seria ~73% (porque 73% no se van).
Pero tu recall seria 0% — no detectaste a NADIE que se fue.

Para churn, **recall** es muy importante: preferimos decir "este se va" por error
(y ofrecerle un descuento innecesario) a no detectar que se va y perderlo.

Tambien genera:
- **Confusion matrix**: tabla de 2x2 mostrando aciertos y errores
- **ROC curve**: grafica que muestra el balance entre detectar churn vs falsas alarmas

#### predict.py - El predictor

Funciones simples para cargar un modelo guardado y predecir:

```python
pipeline = joblib.load("models/model.pkl")
predictions = pipeline.predict(datos_nuevos)
probabilities = pipeline.predict_proba(datos_nuevos)[:, 1]
```

`predict_proba` da la **probabilidad** de churn (0.0 a 1.0), no solo 0 o 1.
Esto es mas util: un cliente con 0.9 de probabilidad es mas urgente que uno con 0.4.

#### registry.py - El registro de modelos

MLflow tiene un **Model Registry** que funciona como un sistema de promocion:

```
Modelo entrenado  -->  [Staging]  -->  [Production]
                        (pruebas)      (sirviendo a usuarios)
```

```python
# Registrar un modelo
register_model(run_id="abc123")

# Promover a produccion
promote_model(version="3", stage="Production")

# Cargar el modelo de produccion
model = load_production_model()
```

Esto evita que pongas en produccion un modelo malo por accidente.
Siempre puedes volver a una version anterior.

---

### pipelines/ - Orquestacion con Prefect

```
pipelines/
  training_pipeline.py    --> Pipeline completo de entrenamiento
  inference_pipeline.py   --> Pipeline de prediccion en batch
  monitoring_pipeline.py  --> Pipeline de monitoreo
```

**Que es Prefect?** Es un orquestador. Piensa en el como un "director de orquesta"
que coordina todos los pasos, maneja reintentos, y te avisa si algo falla.

#### training_pipeline.py

Define un **flow** (flujo) con **tasks** (tareas):

```python
@flow(name="training-pipeline")
def training_pipeline():
    df = load_data_task(raw_path)        # Paso 1
    df = validate_data_task(df)          # Paso 2
    df = clean_data_task(df)             # Paso 3
    df = engineer_features_task(df)      # Paso 4
    X_train, X_test, y_train, y_test = split_data_task(df)  # Paso 5
    save_processed_task(...)             # Paso 6
    train_model_task(...)                # Paso 7
```

**Por que no simplemente llamar las funciones directamente?**

Porque Prefect te da:
- **Reintentos automaticos**: `@task(retries=2)` — si falla, lo intenta de nuevo
- **Visibilidad**: ves el estado de cada paso en una UI web
- **Programacion**: puedes decir "corre esto cada lunes a las 6am"
- **Notificaciones**: te avisa por Slack/email si algo falla

#### inference_pipeline.py

Similar pero para hacer predicciones en lote:

```
Cargar nuevos clientes --> Preprocesar --> Predecir --> Guardar resultados
```

Util para: "dame las predicciones de todos los clientes de este mes".

#### monitoring_pipeline.py

Corre periodicamente para verificar que el modelo sigue funcionando:

```
Cargar datos de referencia (training) --> Cargar datos actuales (produccion)
    --> Detectar drift --> Generar reporte --> Alertar si hay problemas
```

---

### serving/ - API con FastAPI

```
serving/
  schemas.py  --> Define la forma de los datos de entrada/salida
  app.py      --> La aplicacion web
```

#### schemas.py - Contratos de datos

Define exactamente que datos espera la API y que devuelve:

```python
class CustomerInput(BaseModel):
    gender: str           # "Male" o "Female"
    tenure: int           # Meses de antiguedad
    MonthlyCharges: float # Cargo mensual
    Contract: str         # "Month-to-month", "One year", "Two year"
    # ... etc

class PredictionResponse(BaseModel):
    churn_prediction: int    # 0 o 1
    churn_probability: float # 0.0 a 1.0
    risk_level: str          # "low", "medium", "high"
```

**Por que Pydantic?** Valida automaticamente. Si alguien manda `tenure: "abc"`,
la API responde con un error claro en vez de romperse.

#### app.py - Los endpoints

La API tiene 3 endpoints:

**GET /health** - Esta vivo el servicio?
```json
{
    "status": "healthy",
    "model_loaded": true,
    "version": "0.1.0"
}
```

**POST /predict** - Predecir un cliente:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "tenure": 2,
    "MonthlyCharges": 90.0,
    "Contract": "Month-to-month",
    ...
  }'
```

Respuesta:
```json
{
    "churn_prediction": 1,
    "churn_probability": 0.82,
    "risk_level": "high"
}
```

**POST /predict/batch** - Predecir muchos clientes a la vez:
```json
{
    "customers": [cliente1, cliente2, ...],
}
```

**Lifespan:** Cuando la API arranca, carga el modelo una sola vez en memoria.
Asi cada prediccion es rapida (no tiene que leer el archivo cada vez).

---

### monitoring/ - Vigilancia continua

```
monitoring/
  drift_detection.py  --> Detecta si los datos cambiaron
  performance.py      --> Mide si el modelo sigue siendo bueno
  alerts.py           --> Sistema de alertas
```

#### drift_detection.py - Los datos estan cambiando?

**Que es data drift?** Imagina que entrenaste tu modelo con datos de 2024.
En 2025, la empresa empieza a ofrecer planes nuevos que no existian.
Los datos de produccion ahora son DIFERENTES a los de entrenamiento.
El modelo puede empezar a predecir mal.

**Evidently** compara los datos de entrenamiento contra los datos actuales:

```python
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=training_data, current_data=production_data)
```

Genera un reporte HTML bonito que muestra:
- Cuantas columnas cambiaron significativamente
- Que distribucion cambio y como
- Si hay drift general o solo en algunas features

#### alerts.py - Sistema de alarmas

Basado en los resultados del monitoreo, genera alertas con niveles:

```
INFO     --> "No hay drift, todo bien"          --> No hacer nada
WARNING  --> "Drift leve detectado"             --> Vigilar de cerca
CRITICAL --> "Drift severo en 50%+ de features" --> REENTRENAR YA
```

---

### docker/ - Contenedores

```
docker/
  Dockerfile.serve    --> Imagen para la API
  Dockerfile.train    --> Imagen para entrenamiento
  Dockerfile.monitor  --> Imagen para monitoreo
```

**Que es Docker?** Empaqueta tu codigo + dependencias en una "caja" que corre
igual en cualquier maquina. No mas "en mi maquina si funciona".

El `Dockerfile.serve` usa **multi-stage build**:
```dockerfile
# Etapa 1: Instalar dependencias (imagen grande)
FROM python:3.12-slim AS builder
RUN pip install .

# Etapa 2: Copiar solo lo necesario (imagen pequena)
FROM python:3.12-slim
COPY --from=builder ...
```

Resultado: imagen mas liviana y segura.

---

### .github/workflows/ - CI/CD

```
.github/workflows/
  ci.yml      --> Se ejecuta en cada push/PR
  train.yml   --> Se ejecuta manual o programado
  deploy.yml  --> Se ejecuta al hacer push a main
```

#### ci.yml - Integracion Continua

Cada vez que haces push o abres un PR, automaticamente:

```
1. Lint (ruff)       --> Revisa estilo de codigo
2. Type check (mypy) --> Revisa tipos
3. Tests (pytest)    --> Corre los 22 tests

Si ALGO falla --> el PR se marca en rojo --> no puedes mergear
```

Esto evita que codigo roto llegue a produccion.

#### train.yml - Re-entrenamiento

Se puede disparar:
- **Manual**: desde GitHub Actions, eliges que modelo entrenar
- **Programado**: cada lunes a las 6am automaticamente

```
1. Descargar datos con DVC
2. Entrenar modelo
3. Subir artefactos con DVC
```

#### deploy.yml - Despliegue

Cuando haces push a `main`:

```
1. Construir imagen Docker
2. Subir a Amazon ECR (registro de imagenes)
3. Conectarse al servidor EC2 por SSH
4. Descargar la nueva imagen
5. Reiniciar el contenedor
```

Todo automatico. Haces push y en minutos la nueva version esta en produccion.

---

### tests/ - Pruebas

```
tests/
  conftest.py              --> Datos sinteticos compartidos
  unit/
    test_processing.py     --> Tests de limpieza de datos
    test_features.py       --> Tests de feature engineering
  integration/
    test_api.py            --> Tests de la API
```

#### conftest.py - La fabrica de datos falsos

En vez de necesitar el CSV real de Kaggle para correr tests, creamos datos sinteticos:

```python
@pytest.fixture
def raw_telco_df():
    # Crea un DataFrame con 200 filas que se parece al real
    df = pd.DataFrame({
        "customerID": ["CUST-0001", "CUST-0002", ...],
        "gender": ["Male", "Female", ...],
        "tenure": [5, 34, 67, ...],
        ...
    })
    return df
```

**Fixtures** son funciones que preparan datos para los tests. `pytest` las inyecta
automaticamente cuando un test las pide como argumento.

#### test_processing.py - 11 tests de datos

Verifica cosas como:
```python
# La columna Churn debe ser 0 o 1, no "Yes"/"No"
def test_clean_data_encodes_target():
    assert set(cleaned["Churn"].unique()) == {0, 1}

# customerID debe desaparecer (no es una feature util)
def test_clean_data_drops_customer_id():
    assert "customerID" not in cleaned.columns

# Train + test deben sumar el total original
def test_split_preserves_size():
    assert len(X_train) + len(X_test) == len(df)

# La variable target NO debe estar en X (seria trampa!)
def test_split_no_target_leak():
    assert "Churn" not in X_train.columns
```

#### test_features.py - 6 tests de features

```python
# charge_per_month debe existir y ser TotalCharges/tenure
def test_adds_charge_per_month():
    assert "charge_per_month" in result.columns

# tenure_group solo puede tener estos valores
def test_adds_tenure_group():
    valid = {"0-12", "13-24", "25-48", "49-72", "73+"}
    assert actual_groups.issubset(valid)

# No debe modificar el DataFrame original
def test_does_not_modify_original():
    original_cols = set(df.columns)
    add_engineered_features(df)
    assert set(df.columns) == original_cols  # Sin cambios
```

#### test_api.py - 5 tests de la API

```python
# /health debe responder 200
def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200

# /predict debe devolver una prediccion valida
def test_predict_single():
    response = client.post("/predict", json=customer_data)
    assert data["churn_prediction"] in [0, 1]
    assert 0 <= data["churn_probability"] <= 1

# Sin modelo cargado, debe responder 503 (servicio no disponible)
def test_predict_without_model():
    response = client.post("/predict", json=customer_data)
    assert response.status_code == 503
```

---

## El flujo completo (de principio a fin)

```
PASO 1: Descargar datos
  python scripts/download_data.py
  (Descarga CSV de Kaggle a data/raw/telco_churn.csv)

PASO 2: Procesar datos
  python -m churn_prediction.data.processing
  (Limpia, crea features, divide train/test)
  Resultado: data/processed/train.csv y test.csv

PASO 3: Entrenar modelo
  python -m churn_prediction.models.train
  (Entrena XGBoost, registra en MLflow)
  Resultado: models/model.pkl y models/metrics.json

PASO 4: Servir predicciones
  make serve
  (Levanta API en localhost:8000)
  Ahora puedes hacer: curl localhost:8000/predict -d '{...}'

PASO 5: Monitorear
  python -m churn_prediction.pipelines.monitoring_pipeline
  (Genera reportes de drift en monitoring/reports/)
```

O con el pipeline orquestado:

```
python -m churn_prediction.pipelines.training_pipeline
(Hace los pasos 1-3 automaticamente con reintentos y logging)
```

O con Docker:

```
docker compose up
(Levanta TODO: MLflow + Prefect + API + Monitoreo)
```

---

## Herramientas y por que las elegimos

| Herramienta | Para que sirve | Alternativa que NO usamos |
|---|---|---|
| **pandas** | Manipular tablas de datos | polars (mas rapido pero menos ecosistema) |
| **scikit-learn** | Preprocessamiento y modelos base | -- |
| **XGBoost** | Modelo principal (gradient boosting) | CatBoost |
| **LightGBM** | Modelo alternativo (mas rapido) | -- |
| **MLflow** | Rastrear experimentos y modelos | Weights & Biases |
| **DVC** | Versionar datos y modelos | Git LFS |
| **Prefect** | Orquestar pipelines | Airflow (mas complejo) |
| **FastAPI** | Servir predicciones como API | Flask (mas viejo) |
| **Evidently** | Monitorear drift | NannyML |
| **Docker** | Empaquetar servicios | -- |
| **GitHub Actions** | CI/CD automatizado | Jenkins, GitLab CI |
| **ruff** | Linting rapido de Python | flake8 + isort |
| **pytest** | Tests | unittest (mas verbose) |
| **Pydantic** | Validacion de datos y config | dataclasses |

---

## Glosario de terminos

| Termino | Significado |
|---|---|
| **Churn** | Cuando un cliente abandona el servicio |
| **Feature** | Una columna/variable que el modelo usa para predecir |
| **Feature Engineering** | Crear nuevas features a partir de las existentes |
| **Pipeline** | Secuencia de pasos que transforma datos |
| **Drift** | Cuando los datos de produccion son diferentes a los de entrenamiento |
| **Endpoint** | URL a la que puedes enviar/recibir datos (ej: /predict) |
| **Fixture** | Dato de prueba reutilizable en tests |
| **Hiperparametro** | Configuracion del modelo que TU eliges (no se aprende de los datos) |
| **One-Hot Encoding** | Convertir categorias a columnas de 0s y 1s |
| **Stratified Split** | Dividir datos manteniendo la proporcion de la variable objetivo |
| **CI/CD** | Automatizar pruebas (CI) y despliegue (CD) |
| **Lifespan** | Codigo que corre al iniciar/apagar la API |
| **MLOps** | Practicas para llevar modelos de ML a produccion de forma confiable |

---

## Errores comunes y como evitarlos

**1. "TotalCharges tiene espacios en blanco"**
El dataset real de Kaggle tiene valores como `" "` en TotalCharges para clientes
con tenure=0. Por eso usamos `pd.to_numeric(errors="coerce")` y luego `fillna(0)`.

**2. "El modelo dice que nadie se va"**
Esto pasa por desbalanceo de clases (73% vs 27%). Solucion: `scale_pos_weight`
en XGBoost o `class_weight="balanced"` en Logistic Regression.

**3. "El modelo funciona bien en test pero mal en produccion"**
Probablemente data drift. El pipeline de monitoreo con Evidently detecta esto.

**4. "Cambie los datos y nada cambia al re-entrenar"**
Usa `dvc repro` en vez de correr scripts a mano. DVC detecta que cambio y
re-ejecuta solo lo necesario.

**5. "La API tarda mucho en responder"**
El modelo se carga una sola vez al iniciar (lifespan). Si sigue lento,
revisa que no estes haciendo preprocessing innecesario por request.

---

## Como seguir aprendiendo

1. **Descarga el dataset** de Kaggle y corre el pipeline completo
2. **Experimenta** cambiando hiperparametros en los YAML
3. **Abre MLflow UI** (`make mlflow`) y compara experimentos
4. **Rompe cosas** a proposito y ve como los tests te avisan
5. **Agrega un nuevo modelo** (ej: Random Forest) creando un nuevo YAML
6. **Corre el EDA notebook** para entender los datos visualmente

El codigo esta disenado para ser modular: puedes cambiar una pieza sin romper
las demas. Ese es el poder de MLOps.
