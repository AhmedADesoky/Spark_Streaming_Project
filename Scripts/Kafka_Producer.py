import json
import os
import time
import random
from datetime import datetime

import pandas as pd
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

KAFKA_BROKER       = os.environ.get("KAFKA_BROKER", "localhost:9092")
TOPIC              = os.environ.get("KAFKA_TOPIC", "music-interactions")
NUM_PARTITIONS     = 2
REPLICATION_FACTOR = 1
BASE = os.environ.get(
    "PROJECT_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def ensure_topic():
    admin = KafkaAdminClient(bootstrap_servers=KAFKA_BROKER, client_id="topic-setup")
    try:
        admin.create_topics([
            NewTopic(
                name=TOPIC,
                num_partitions=NUM_PARTITIONS,
                replication_factor=REPLICATION_FACTOR,
            )
        ])
        print(f"Created topic '{TOPIC}' with {NUM_PARTITIONS} partitions")
        print("Partitioning key = song_id  →  same song always lands on same partition")
    except TopicAlreadyExistsError:
        print(f"Topic '{TOPIC}' already exists")
    finally:
        admin.close()


def load_ids():
    csv_path = os.path.join(BASE, "Data", "spotify_rec_dataset.csv")
    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path, usecols=["user_id", "song_id"], nrows=200_000)
        user_ids = df["user_id"].dropna().astype(str).unique().tolist()
        song_ids = df["song_id"].dropna().astype(str).unique().tolist()
        print(f"Loaded {len(user_ids)} users, {len(song_ids)} songs from dataset")
    else:
        print("Dataset not found — using synthetic IDs")
        user_ids = [str(i) for i in range(1, 201)]
        song_ids = [str(i) for i in range(1, 501)]
    return user_ids, song_ids


def main():
    for attempt in range(1, 11):
        try:
            ensure_topic()
            break
        except Exception as exc:
            print(f"[RETRY] Kafka not ready (attempt {attempt}/10): {exc}")
            if attempt == 10:
                print("[ERROR] Kafka unreachable after 10 attempts. Is Kafka running on localhost:9092?")
                return
            time.sleep(5)

    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        key_serializer=lambda k: str(k).encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    user_ids, song_ids = load_ids()
    print(f"Sending to topic '{TOPIC}' on {KAFKA_BROKER}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            if random.random() < 0.15:
                viral_song = random.choice(song_ids)
                events = [
                    {
                        "user_id":   random.choice(user_ids),
                        "song_id":   viral_song,
                        "rating":    round(random.uniform(3.5, 5.0), 1),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                    for _ in range(5)
                ]
            else:
                events = [
                    {
                        "user_id":   random.choice(user_ids),
                        "song_id":   random.choice(song_ids),
                        "rating":    round(random.uniform(0.5, 5.0), 1),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                ]

            for event in events:
                producer.send(TOPIC, key=event["song_id"], value=event)
                partition = abs(hash(event["song_id"])) % NUM_PARTITIONS
                print(
                    f"[SENT] partition={partition} | user={event['user_id']} "
                    f"song={event['song_id']} rating={event['rating']}"
                )

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()
