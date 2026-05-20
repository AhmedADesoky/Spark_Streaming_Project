import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, collect_list, explode, struct
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer

BASE = os.environ.get(
    "PROJECT_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

spark = (
    SparkSession.builder.appName("ALS_Music_Training")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

try:
    csv_path = os.path.join(BASE, "Data", "spotify_rec_dataset.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            "Run  python3 Scripts/Data_Prep.py  first."
        )

    raw_df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(csv_path)
    )

    ratings_df = (
        raw_df.select(
            col("user_id").cast("string").alias("user_id"),
            col("song_id").cast("string").alias("song_id"),
            col("rating").cast("float").alias("rating"),
            col("timestamp").cast("string").alias("timestamp"),
        )
        .filter(col("user_id").isNotNull())
        .filter(col("song_id").isNotNull())
        .filter(col("rating").between(0.5, 5.0))
    )

    total_records = ratings_df.count()
    print(f"Total valid interactions: {total_records:,}")

    if total_records == 0:
        raise ValueError("No valid records found.")

    user_indexer = StringIndexer(
        inputCol="user_id", outputCol="user_index", handleInvalid="skip"
    ).fit(ratings_df)
    song_indexer = StringIndexer(
        inputCol="song_id", outputCol="song_index", handleInvalid="skip"
    ).fit(ratings_df)

    indexed_df = user_indexer.transform(ratings_df)
    indexed_df = song_indexer.transform(indexed_df)
    indexed_df = indexed_df.select(
        col("user_index").cast("int").alias("user_index"),
        col("song_index").cast("int").alias("song_index"),
        col("rating").alias("rating"),
    )

    train_df, test_df = indexed_df.randomSplit([0.8, 0.2], seed=42)

    als = ALS(
        rank=12,
        maxIter=10,
        regParam=0.1,
        userCol="user_index",
        itemCol="song_index",
        ratingCol="rating",
        coldStartStrategy="drop",
        nonnegative=True,
    )

    print("Training ALS model on music ratings...")
    model = als.fit(train_df)

    evaluator = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    )
    rmse = evaluator.evaluate(model.transform(test_df))
    print(f"RMSE = {rmse:.4f}")

    if rmse > 1.5:
        print(f"RMSE {rmse:.4f} > 1.5 — retraining with stronger parameters")
        model = ALS(
            rank=20,
            maxIter=15,
            regParam=0.05,
            userCol="user_index",
            itemCol="song_index",
            ratingCol="rating",
            coldStartStrategy="drop",
            nonnegative=True,
        ).fit(train_df)
        rmse = evaluator.evaluate(model.transform(test_df))
        print(f"[TUNE] Tuned RMSE = {rmse:.4f}")

    user_labels = user_indexer.labels
    song_labels = song_indexer.labels

    user_map = spark.createDataFrame(
        [(i, user_labels[i]) for i in range(len(user_labels))],
        ["user_index", "user_id"],
    )
    song_map = spark.createDataFrame(
        [(i, song_labels[i]) for i in range(len(song_labels))],
        ["song_index", "song_id"],
    )

    user_recs = model.recommendForAllUsers(5)
    exploded = user_recs.select(
        col("user_index"), explode(col("recommendations")).alias("rec")
    ).select(
        col("user_index"),
        col("rec.song_index").alias("song_index"),
        col("rec.rating").alias("rating"),
    )

    recs_with_ids = (
        exploded
        .join(song_map, on="song_index", how="left")
        .join(user_map, on="user_index", how="left")
        .select("user_id", "song_id", "rating")
    )

    final_recs = recs_with_ids.groupBy("user_id").agg(
        collect_list(struct(col("song_id"), col("rating"))).alias("recommendations")
    )

    os.makedirs(os.path.join(BASE, "Output"), exist_ok=True)
    os.makedirs(os.path.join(BASE, "Models"), exist_ok=True)

    final_recs.write.mode("overwrite").parquet(
        os.path.join(BASE, "Output", "User_Recommendations")
    )
    model.write().overwrite().save(os.path.join(BASE, "Models", "Als_Model"))

    print(f"Model saved    → {BASE}/Models/Als_Model")
    print(f"Recs saved     → {BASE}/Output/User_Recommendations")
    print(f"Final RMSE     = {rmse:.4f}")
    print("Training complete")

finally:
    spark.stop()
