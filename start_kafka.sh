#!/usr/bin/env bash
# start_kafka.sh  –  Run this ONCE in its own WSL terminal before the producer.
# It starts ZooKeeper, waits for it to be ready, then starts the Kafka broker.
# Leave this terminal open (Ctrl+C to stop both services).

KAFKA_HOME=~/kafka_2.13-3.7.0

echo "[KAFKA] Starting ZooKeeper..."
"$KAFKA_HOME/bin/zookeeper-server-start.sh" "$KAFKA_HOME/config/zookeeper.properties" &
ZK_PID=$!

# Wait until ZooKeeper is accepting connections on port 2181
for i in $(seq 1 20); do
    if timeout 1 bash -c 'echo > /dev/tcp/localhost/2181' 2>/dev/null; then
        echo "[KAFKA] ZooKeeper ready."
        break
    fi
    echo "[KAFKA] Waiting for ZooKeeper... ($i/20)"
    sleep 2
done

echo "[KAFKA] Starting Kafka broker..."
"$KAFKA_HOME/bin/kafka-server-start.sh" "$KAFKA_HOME/config/server.properties" &
KAFKA_PID=$!

# Wait until Kafka is listening on port 9092
for i in $(seq 1 30); do
    if timeout 1 bash -c 'echo > /dev/tcp/localhost/9092' 2>/dev/null; then
        echo "[KAFKA] ✓ Kafka broker is READY on localhost:9092"
        echo "[KAFKA] ZK PID=$ZK_PID  Kafka PID=$KAFKA_PID"
        echo "[KAFKA] Leave this terminal open. Press Ctrl+C to stop."
        break
    fi
    echo "[KAFKA] Waiting for Kafka broker... ($i/30)"
    sleep 2
done

# Keep script alive so Ctrl+C shuts both services cleanly
trap "echo 'Stopping...'; kill $KAFKA_PID $ZK_PID; wait" INT TERM
wait $KAFKA_PID
