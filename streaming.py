"""Simulation temps réel : un fichier par heure, lu par Spark Structured Streaming.

Pour chaque observation à l'heure t : niveau de congestion observé à t,
prévision du volume et du niveau à t+1.  Lancer traffic.py avant.
"""
import json, shutil
from datetime import datetime, timedelta

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from traffic import (LEVELS, MODELS, OUT, ROOT, TEST_START, clean, features, holiday_dates, load_raw, spark_session)

N_HOURS = 48
WORK = ROOT / "stream"
FMT = "%Y-%m-%d %H:%M:%S"


def fit_fallback(raw, holidays):
    """Même modèle que traffic.py (forêt aléatoire, données avant TEST_START), sans passer par le disque."""
    from pyspark.ml import Pipeline
    from pyspark.ml.regression import RandomForestRegressor
    from traffic import SEED, stages
    train = features(clean(raw), holidays).where(
        F.col("traffic_volume").isNotNull() & (F.col("ts") < TEST_START))
    q50, q80 = train.approxQuantile("traffic_volume", [0.5, 0.8], 0.001)
    rf = RandomForestRegressor(labelCol="traffic_volume", numTrees=60, maxDepth=12, seed=SEED)
    return Pipeline(stages=stages() + [rf]).fit(train), {"q50": q50, "q80": q80}


def main():
    spark = spark_session()
    raw = load_raw(spark).cache()
    columns = raw.columns
    schema = StructType([StructField(c, StringType()) for c in columns])
    holidays = holiday_dates(raw).cache()
    try:
        model = PipelineModel.load(str(MODELS / "regression"))
        seuils = json.loads((MODELS / "meta.json").read_text())
    except Exception:
        print("Modèle sauvegardé introuvable : réentraînement (forêt aléatoire) avant la simulation...")
        model, seuils = fit_fallback(raw, holidays)

    def level(v):
        return LEVELS[2 if v >= seuils["q80"] else 1 if v >= seuils["q50"] else 0]

    start = datetime.strptime(TEST_START + " 00:00:00", FMT)
    warm = (start - timedelta(days=8)).strftime(FMT)
    history = [r.asDict() for r in raw.where((F.col("date_time") >= warm) & (F.col("date_time") < start.strftime(FMT))).collect()]
    future = [r.asDict() for r in raw.where(F.col("date_time") >= start.strftime(FMT))
              .orderBy("date_time").limit(N_HOURS * 6).collect()]
    hours = sorted({r["date_time"] for r in future})[:N_HOURS]

    shutil.rmtree(WORK, ignore_errors=True)
    source, staging = WORK / "incoming", WORK / "staging"
    source.mkdir(parents=True)
    staging.mkdir()
    results, waiting = [], {}

    def process(batch, batch_id):
        rows = [r.asDict() for r in batch.collect()]
        for now in sorted({r["date_time"] for r in rows}):
            t = datetime.strptime(now, FMT)
            current = [r for r in rows if r["date_time"] == now]
            history.extend(current)
            limit = (t - timedelta(days=8)).strftime(FMT)
            history[:] = [r for r in history if r["date_time"] >= limit]

            volume = float(current[0]["traffic_volume"])
            previous = waiting.pop(now, None)
            following = (t + timedelta(hours=1)).strftime(FMT)
            empty = {c: None for c in columns}
            empty["date_time"] = following
            frame = spark.createDataFrame([[r[c] for c in columns] for r in history + [empty]], schema)
            target = features(clean(frame), holidays).where(
                F.col("ts") == F.to_timestamp(F.lit(following)))
            out = model.transform(target).select("prediction").collect()
            forecast = out[0][0] if out else None
            if forecast is not None:
                waiting[following] = forecast
            line = {"heure": now, "volume": volume, "niveau": level(volume),
                    "prevision_faite_pour_cette_heure": previous,
                    "prevision_h+1": None if forecast is None else round(forecast),
                    "niveau_h+1": None if forecast is None else level(forecast),
                    "alerte": forecast is not None and level(forecast) == LEVELS[2]}
            results.append(line)
            OUT.mkdir(exist_ok=True)
            (OUT / "streaming.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(line, flush=True)

    query = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 1)
             .json(str(source)).writeStream.foreachBatch(process)
             .option("checkpointLocation", str(WORK / "checkpoint")).start())
    try:
        for i, hour in enumerate(hours):
            tmp = staging / f"{i:04d}.json"
            tmp.write_text("\n".join(json.dumps(r) for r in future if r["date_time"] == hour))
            tmp.rename(source / tmp.name)  
            query.processAllAvailable()
    finally:
        query.stop()

    OUT.mkdir(exist_ok=True)
    (OUT / "streaming.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    errors = [abs(r["volume"] - r["prevision_faite_pour_cette_heure"]) for r in results
              if r["prevision_faite_pour_cette_heure"] is not None]
    if errors:
        print(f"MAE en flux sur {len(errors)} heures : {sum(errors) / len(errors):.1f}")
    spark.stop()


if __name__ == "__main__":
    main()