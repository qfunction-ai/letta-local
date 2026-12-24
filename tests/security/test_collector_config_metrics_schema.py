"""The shipped collector configs must not carry the removed metrics address key.

Collector 0.166.0 removed `service.telemetry.metrics.address` from its schema
(the MetricsConfigV030 migration moved internal-metric exposure to the
`readers` list), so the collector exits on any config that still sets the
key. The ClickHouse and SigNoz configs shipped with 0.16.44 still set it, and
the released 0.16.44 image starts a collector that exits on its config while
the server keeps running without the export. The image package moved the key
to the readers schema; this test keeps every shipped config free of the
removed key.
"""

import pathlib

import yaml

OTEL = pathlib.Path(__file__).resolve().parents[2] / "otel"

NAMES = (
    "otel-collector-config-file.yaml",
    "otel-collector-config-clickhouse.yaml",
    "otel-collector-config-signoz.yaml",
)


def test_no_shipped_collector_config_sets_the_removed_metrics_address_key():
    for name in NAMES:
        doc = yaml.safe_load((OTEL / name).read_text())
        metrics = (doc.get("service") or {}).get("telemetry", {}).get("metrics") or {}
        assert "address" not in metrics, (
            f"{name}: service.telemetry.metrics sets 'address', a key the collector's"
            " MetricsConfigV030 schema removed — the collector exits on its config"
            " instead of starting"
        )
