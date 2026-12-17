"""Préparation, analyse exploratoire, prédiction à H+1 et niveaux de congestion."""
import io, json, os, sys, time, urllib.request, zipfile
from pathlib import Path

os.environ["TZ"] = "UTC"
if hasattr(time, "tzset"):
    time.tzset()
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
if os.name == "nt" and Path("C:/hadoop/bin/winutils.exe").exists():
    os.environ.setdefault("HADOOP_HOME", "C:\\hadoop")
    os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ["PATH"]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession, functions as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
MODELS = ROOT / "models"
URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
VAL_START, TEST_START = "2017-04-01", "2017-10-01"
LAGS = [1, 2, 3, 24, 168]
NUMERIC = [f"lag_{k}" for k in LAGS] + ["temp_c_f", "rain_f", "snow_f", "clouds_f", "is_weekend", "is_holiday"]
CATEGORICAL = ["hour", "dow", "month", "weather"]
LEVELS = ["Fluide", "Dense", "Congestion"]
SEED = 42


def spark_session():
    spark = (SparkSession.builder.appName("trafic-I94").master("local[*]")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "4g")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def find_data():
    DATA.mkdir(exist_ok=True)
    found = sorted(DATA.glob("*.csv*"))
    if found:
        return str(found[0])
    print("Téléchargement du jeu de données UCI...")
    with urllib.request.urlopen(URL, timeout=60) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)
    return str(sorted(DATA.glob("*.csv*"))[0])


def load_raw(spark):
    return spark.read.csv(find_data(), header=True, inferSchema=False)


def clean(raw):
    """Typage, valeurs aberrantes et une seule ligne par heure."""
    num = lambda c: F.col(c).cast("double")
    df = raw.select(
        F.to_timestamp("date_time").alias("ts"),
        F.when(num("temp") > 200, num("temp") - 273.15).alias("temp_c"),
        F.when(num("rain_1h").between(0, 100), num("rain_1h")).alias("rain"),
        F.when(num("snow_1h").between(0, 100), num("snow_1h")).alias("snow"),
        num("clouds_all").alias("clouds"),
        F.col("weather_main").alias("weather"),
        num("traffic_volume").alias("traffic_volume"))
    return df.groupBy("ts").agg(
        F.avg("temp_c").alias("temp_c"), F.max("rain").alias("rain"),
        F.max("snow").alias("snow"), F.avg("clouds").alias("clouds"),
        F.min("weather").alias("weather"), F.avg("traffic_volume").alias("traffic_volume"))


def holiday_dates(raw):
    """Le jeu ne marque le jour férié que sur certaines heures : on l'étend au jour entier."""
    return (raw.where(F.col("holiday").isNotNull() & (F.col("holiday") != "None"))
            .select(F.to_date(F.to_timestamp("date_time")).alias("day"))
            .distinct().withColumn("is_holiday", F.lit(1.0)))


def features(hourly, holidays):
    """Variables pour l'heure ts, à partir d'informations connues avant ts."""
    def shifted(k, cols):
        return hourly.select((F.col("ts") + F.expr(f"INTERVAL {k} HOURS")).alias("ts"), *cols)

    df = hourly.select("ts", "traffic_volume")
    # Jointure sur l'horodatage (et non sur le rang) à cause des trous de la série
    for k in LAGS:
        df = df.join(shifted(k, [F.col("traffic_volume").alias(f"lag_{k}")]), "ts", "left")
    # Météo de l'heure précédente : celle de ts n'est pas connue au moment de prédire
    weather = [F.col(c) for c in ["temp_c", "rain", "snow", "clouds", "weather"]]
    df = df.join(shifted(1, weather), "ts", "left")
    df = (df.withColumn("day", F.to_date("ts"))
          .join(F.broadcast(holidays), "day", "left")
          .fillna(0.0, ["is_holiday"])
          .withColumn("hour", F.hour("ts").cast("string"))
          .withColumn("dow", F.dayofweek("ts").cast("string"))
          .withColumn("month", F.month("ts").cast("string"))
          .withColumn("is_weekend", F.dayofweek("ts").isin(1, 7).cast("double"))
          .fillna("Unknown", ["weather"]))
    return df.dropna(subset=[f"lag_{k}" for k in LAGS])


def stages():
    imputed = ["temp_c", "rain", "snow", "clouds"]
    return [
        Imputer(inputCols=imputed, outputCols=[c + "_f" for c in imputed], strategy="median"),
        StringIndexer(inputCols=CATEGORICAL, outputCols=[c + "_i" for c in CATEGORICAL],
                      handleInvalid="keep"),
        OneHotEncoder(inputCols=[c + "_i" for c in CATEGORICAL],
                      outputCols=[c + "_v" for c in CATEGORICAL]),
        VectorAssembler(inputCols=NUMERIC + [c + "_v" for c in CATEGORICAL],
                        outputCol="features")]


def reg_metrics(pred, col="prediction"):
    ev = RegressionEvaluator(labelCol="traffic_volume", predictionCol=col)
    return {m.upper(): round(ev.evaluate(pred, {ev.metricName: m}), 3)
            for m in ["rmse", "mae", "r2"]}


def add_level(df, value, q50, q80, name):
    return df.withColumn(name, F.when(F.col(value) >= q80, 2.0)
                         .when(F.col(value) >= q50, 1.0).otherwise(0.0))


def class_metrics(pred, col):
    cm = {(int(r["level"]), int(r[col])): r["count"]
          for r in pred.groupBy("level", col).count().collect()}
    total = sum(cm.values())
    out = {"accuracy": sum(cm.get((i, i), 0) for i in range(3)) / total}
    f1s = []
    for i, label in enumerate(LEVELS):
        tp = cm.get((i, i), 0)
        real = sum(cm.get((i, j), 0) for j in range(3))
        said = sum(cm.get((j, i), 0) for j in range(3))
        p, r = tp / said if said else 0.0, tp / real if real else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        out[f"precision_{label}"], out[f"rappel_{label}"] = p, r
    out["f1_macro"] = sum(f1s) / 3
    out = {k: round(v, 3) for k, v in out.items()}
    out["matrice_confusion"] = [[cm.get((i, j), 0) for j in range(3)] for i in range(3)]
    return out


def save_plot(frame, x, y, name, title, kind="line"):
    ax = frame.plot(x=x, y=y, kind=kind, figsize=(10, 4), title=title)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / name, dpi=130)
    plt.close("all")


def eda(raw, hourly):
    stats = {"lignes_brutes": raw.count(), "heures_uniques": hourly.count()}
    bounds = hourly.agg(F.min("ts").cast("string"), F.max("ts").cast("string")).first()
    stats["debut"], stats["fin"] = bounds[0], bounds[1]
    span = hourly.agg((F.max(F.unix_timestamp("ts")) - F.min(F.unix_timestamp("ts"))) / 3600).first()[0]
    stats["heures_manquantes"] = int(span) + 1 - stats["heures_uniques"]
    r = raw.agg(F.sum((F.col("temp").cast("double") <= 200).cast("int")),
                F.sum((F.col("rain_1h").cast("double") > 100).cast("int"))).first()
    stats["temperatures_aberrantes"], stats["pluies_aberrantes"] = r[0], r[1]
    hourly.select("traffic_volume", "temp_c", "rain", "snow", "clouds").summary() \
        .toPandas().to_csv(OUT / "statistiques.csv", index=False)
    by_hour = (hourly.withColumn("_type", F.when(F.dayofweek("ts").isin(1, 7), "Week-end")
                                 .otherwise("Semaine"))
               .groupBy(F.hour("ts").alias("heure")).pivot("_type", ["Semaine", "Week-end"]))
    save_plot(by_hour.avg("traffic_volume").orderBy("heure").toPandas(), "heure",
              ["Semaine", "Week-end"], "trafic_par_heure.png", "Volume moyen par heure")
    for expr, name in [(F.month("ts"), "mois"), (F.col("weather"), "meteo")]:
        g = hourly.groupBy(expr.alias(name)).agg(F.avg("traffic_volume").alias("volume")) \
            .orderBy(name).toPandas()
        save_plot(g, name, "volume", f"trafic_par_{name}.png", f"Volume moyen par {name}", "bar")
    return stats


def main():
    OUT.mkdir(exist_ok=True)
    spark = spark_session()
    raw = load_raw(spark).cache()
    hourly = clean(raw).cache()
    holidays = holiday_dates(raw).cache()
    report = {"donnees": eda(raw, hourly)}

    df = features(hourly, holidays).where(F.col("traffic_volume").isNotNull()).cache()
    train = df.where(F.col("ts") < VAL_START)
    val = df.where((F.col("ts") >= VAL_START) & (F.col("ts") < TEST_START))
    fit_all = df.where(F.col("ts") < TEST_START)
    test = df.where(F.col("ts") >= TEST_START)
    report["decoupage"] = {"train": train.count(), "validation": val.count(), "test": test.count()}

    # Références simples à battre
    means = fit_all.groupBy("dow", "hour").agg(F.avg("traffic_volume").alias("habituel"))
    report["references_test"] = {
        "persistance_H-1": reg_metrics(test, "lag_1"),
        "moyenne_jour_heure": reg_metrics(test.join(means, ["dow", "hour"]), "habituel")}

    candidates = {
        "regression_lineaire": LinearRegression(labelCol="traffic_volume", regParam=0.1),
        "foret_aleatoire": RandomForestRegressor(labelCol="traffic_volume", numTrees=60,
                                                 maxDepth=12, seed=SEED),
        "gbt": GBTRegressor(labelCol="traffic_volume", maxIter=80, maxDepth=6,
                            stepSize=0.1, seed=SEED)}
    report["validation"] = {}
    for name, algo in candidates.items():
        start = time.time()
        model = Pipeline(stages=stages() + [algo]).fit(train)
        scores = reg_metrics(model.transform(val))
        scores["duree_s"] = round(time.time() - start, 1)
        report["validation"][name] = scores
        print(name, scores)

    # Choix sur la validation, puis réentraînement ; le test ne sert qu'à la fin
    best = min(report["validation"], key=lambda n: report["validation"][n]["RMSE"])
    model = Pipeline(stages=stages() + [candidates[best]]).fit(fit_all)
    pred = model.transform(test).cache()
    report["meilleur_modele"] = best
    report["test"] = reg_metrics(pred)

    q50, q80 = fit_all.approxQuantile("traffic_volume", [0.5, 0.8], 0.001)
    report["seuils"] = {"q50": q50, "q80": q80}
    clf = RandomForestClassifier(labelCol="level", numTrees=80, maxDepth=12, seed=SEED)
    clf_model = Pipeline(stages=stages() + [clf]).fit(add_level(fit_all, "traffic_volume", q50, q80, "level"))
    direct = clf_model.transform(add_level(test, "traffic_volume", q50, q80, "level"))
    derived = add_level(add_level(pred, "traffic_volume", q50, q80, "level"),
                        "prediction", q50, q80, "level_pred")
    report["congestion"] = {
        "A_seuils_sur_regression": class_metrics(derived, "level_pred"),
        "B_classification_directe": class_metrics(direct, "prediction")}

    week = pred.select("ts", "traffic_volume", "prediction").orderBy("ts").limit(168).toPandas()
    save_plot(week, "ts", ["traffic_volume", "prediction"], "reel_vs_predit.png",
              "Réel et prédit (168 premières heures de test)")

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    MODELS.mkdir(exist_ok=True)
    (MODELS / "meta.json").write_text(json.dumps(report["seuils"]))
    try:
        model.write().overwrite().save(str(MODELS / "regression"))
    except Exception as e:
        print("Sauvegarde du modèle impossible (sous Windows : winutils/Hadoop manquant ?).")
        print("Résultats déjà écrits ; streaming.py réentraînera le modèle.", str(e)[:300])
    spark.stop()


if __name__ == "__main__":
    main()