# Flink 1.20 + the two plugins our SQL job needs:
#   * Kafka connector              -> read txn.raw, write txn.enriched
#   * Avro + Schema Registry format -> decode/encode Avro using the Schema Registry
FROM flink:1.20.3-scala_2.12-java17

ADD --chown=flink:flink \
    https://repo1.maven.org/maven2/org/apache/flink/flink-sql-connector-kafka/3.4.0-1.20/flink-sql-connector-kafka-3.4.0-1.20.jar \
    /opt/flink/lib/
ADD --chown=flink:flink \
    https://repo1.maven.org/maven2/org/apache/flink/flink-sql-avro-confluent-registry/1.20.3/flink-sql-avro-confluent-registry-1.20.3.jar \
    /opt/flink/lib/

# Checkpoint folder owned by the flink user (a named volume is mounted here).
RUN mkdir -p /opt/flink/checkpoints && chown -R flink:flink /opt/flink/checkpoints
