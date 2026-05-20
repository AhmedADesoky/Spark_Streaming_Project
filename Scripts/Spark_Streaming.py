import os
import time
import shutil

import pyspark
from pyspark.sql import SparkSession, Window as WindowSpec
from pyspark.sql.functions import (
    avg, col, concat, count, explode,
    from_json, last, lit, log,
    row_number, when, window,
)
from pyspark.sql.types import FloatType, StringType, StructField, StructType
from pyspark.ml.recommendation import ALSModel

BASE  = os.environ.get(
    "PROJECT_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
KAFKA = os.environ.get("KAFKA_BROKER", "localhost:9092")
TOPIC = os.environ.get("KAFKA_TOPIC", "music-interactions")

_ver       = pyspark.__version__
_scala_ver = "2.13" if int(_ver.split(".")[0]) >= 4 else "2.12"
KAFKA_PKG  = f"org.apache.spark:spark-sql-kafka-0-10_{_scala_ver}:{_ver}"

print(f"[CONFIG] BASE         = {BASE}")
print(f"[CONFIG] PySpark       = {_ver}")
print(f"[CONFIG] Kafka package = {KAFKA_PKG}")

spark = (
    SparkSession.builder
    .appName("Music_RealTime_Recommendation")
    .config("spark.jars.packages", KAFKA_PKG)
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

print("[ML] Loading ALS model...")
als_model = ALSModel.load(os.path.join(BASE, "Models", "Als_Model"))

print("[ML] Loading batch recommendations...")
user_recs_batch = spark.read.parquet(os.path.join(BASE, "Output", "User_Recommendations"))
user_recs_batch.cache()

schema = StructType([
    StructField("user_id",   StringType(), True),
    StructField("song_id",   StringType(), True),
    StructField("rating",    FloatType(),  True),
    StructField("timestamp", StringType(), True),
])

for chk in [
    os.path.join(BASE, "Logs", "Checkpoints", "Item_Window"),
    os.path.join(BASE, "Logs", "Checkpoints", "User_Window"),
]:
    if os.path.isdir(chk):
        shutil.rmtree(chk)

raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", KAFKA)
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .option("failOnDataLoss", "false")
    .load()
)

events = (
    raw_stream.select(
        from_json(col("value").cast("string"), schema).alias("data"),
        col("timestamp").alias("kafka_ts"),
    )
    .select("data.*", "kafka_ts")
    .filter(col("user_id").isNotNull())
    .filter(col("song_id").isNotNull())
    .filter(col("rating").between(0.5, 5.0))
    .withWatermark("kafka_ts", "30 seconds")
)

song_window = events.groupBy(
    window(col("kafka_ts"), "30 seconds", "10 seconds"),
    col("song_id"),
).agg(
    avg("rating").alias("avg_rating"),
    count("*").alias("play_count"),
)

trending = song_window.withColumn(
    "engagement_score",
    (col("avg_rating") / 5.0) * log(col("play_count") + 1),
)

user_window = events.groupBy(
    window(col("kafka_ts"), "30 seconds", "10 seconds"),
    col("user_id"),
).agg(
    count("*").alias("user_play_count"),
    avg("rating").alias("user_avg_rating"),
    (avg("rating") / 5.0).alias("user_like_ratio"),
)

alerts = trending.withColumn(
    "alert",
    when(
        col("avg_rating") > 4.5,
        concat(
            lit("ALERT: Song "), col("song_id"),
            lit(" has HIGH RATING avg="),
            col("avg_rating").cast("string"),
        ),
    ).when(
        col("engagement_score") > 3.5,
        concat(
            lit("ALERT: Song "), col("song_id"),
            lit(" is TRENDING — engagement score "),
            col("engagement_score").cast("string"),
        ),
    ).when(
        col("play_count") > 25,
        concat(
            lit("ALERT: Activity spike — COLD START CANDIDATE song "),
            col("song_id"),
        ),
    ).otherwise(None),
)

user_alerts = user_window.withColumn(
    "user_alert",
    when(
        col("user_play_count") > 20,
        concat(
            lit("ALERT: User "), col("user_id"),
            lit(" activity spike — "), col("user_play_count").cast("string"),
            lit(" plays in 30 s window"),
        ),
    ).otherwise(None),
)


def generate_recommendations(batch_df, epoch_id):
    if batch_df.count() == 0:
        return

    t_start = time.time()

    active_users = batch_df.select("user_id").distinct()
    batch_recs   = user_recs_batch.join(active_users, on="user_id", how="inner")
    if batch_recs.count() == 0:
        return

    stream_signal = batch_df.groupBy("user_id", "song_id").agg(
        last("rating", ignorenulls=True).alias("live_engagement")
    )

    exploded = batch_recs.select(
        col("user_id"), explode(col("recommendations")).alias("rec")
    ).select(
        col("user_id"),
        col("rec.song_id").alias("song_id"),
        col("rec.rating").alias("batch_score"),
    )

    joined = exploded.join(stream_signal, on=["user_id", "song_id"], how="left")

    reranked = joined.withColumn(
        "final_score",
        when(col("live_engagement") > 3, col("batch_score") + 0.5)
        .when(col("live_engagement").isNotNull(), col("batch_score") + 0.2)
        .otherwise(col("batch_score")),
    )

    win = WindowSpec.partitionBy("user_id").orderBy(col("final_score").desc())
    top_5 = (
        reranked.withColumn("rank", row_number().over(win))
        .filter(col("rank") <= 5)
        .select("user_id", "song_id", "final_score", "rank")
    )

    print(f"\n[RECS] Epoch={epoch_id} — Dynamic Top-5 Recommendations:")
    top_5.orderBy("user_id", "rank").show(50, truncate=False)

    latency = time.time() - t_start
    print(f"[LATENCY] Epoch={epoch_id}: {latency:.3f}s [{'OK < 5s' if latency < 5 else 'SLOW > 5s'}]")


def write_analytics_to_parquet(batch_df, epoch_id):
    if batch_df.count() == 0:
        return
    batch_df.drop("window").write.mode("overwrite").parquet(
        os.path.join(BASE, "Output", "Streaming_Analytics")
    )


def write_users_to_parquet(batch_df, epoch_id):
    if batch_df.count() == 0:
        return
    batch_df.drop("window").write.mode("overwrite").parquet(
        os.path.join(BASE, "Output", "User_Activity")
    )
    spike_df = batch_df.filter(col("user_alert").isNotNull())
    if spike_df.count() > 0:
        spike_df.select("user_id", "user_play_count", "user_alert").show(truncate=False)


for d in [
    os.path.join(BASE, "Output", "Streaming_Analytics"),
    os.path.join(BASE, "Output", "User_Activity"),
]:
    os.makedirs(d, exist_ok=True)

q1 = (
    alerts.writeStream
    .outputMode("update")
    .format("console")
    .trigger(processingTime="10 seconds")
    .start()
)

q2 = (
    user_alerts.writeStream
    .outputMode("update")
    .format("console")
    .trigger(processingTime="10 seconds")
    .start()
)

q3 = (
    events.writeStream
    .outputMode("append")
    .foreachBatch(generate_recommendations)
    .trigger(processingTime="10 seconds")
    .start()
)

q4 = (
    alerts.writeStream
    .outputMode("update")
    .foreachBatch(write_analytics_to_parquet)
    .trigger(processingTime="10 seconds")
    .start()
)

q5 = (
    user_alerts.writeStream
    .outputMode("update")
    .foreachBatch(write_users_to_parquet)
    .trigger(processingTime="10 seconds")
    .start()
)

print("[STREAMING] All 5 queries started. Waiting for data")
spark.streams.awaitAnyTermination()
