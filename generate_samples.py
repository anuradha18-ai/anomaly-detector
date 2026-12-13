"""Regenerate the example datasets in sample_data/."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)


def combine(normal, anomalies):
    """Stack normal rows and injected anomalies, adding a 0/1 ground-truth column."""
    return pd.concat([normal.assign(is_anomaly=0), anomalies.assign(is_anomaly=1)], ignore_index=True)


def save(df, name):
    df.round(3).to_csv(f"sample_data/{name}.csv", index=False)


# 1. Credit-card style transactions: a few very large / odd-hour payments.
n = 480
tx = pd.DataFrame({"amount": rng.lognormal(3.5, 0.5, n),
                   "hour": rng.normal(14, 3.5, n).clip(0, 23),
                   "distance_from_home_km": rng.exponential(8, n)})
fraud = pd.DataFrame({"amount": rng.uniform(900, 2500, 20),
                      "hour": rng.choice([2, 3, 4], 20) + rng.normal(0, .4, 20),
                      "distance_from_home_km": rng.uniform(200, 900, 20)})
save(combine(tx, fraud), "transactions")

# 2. Network traffic: two normal clusters plus scans/exfiltration bursts.
n = 485
net = pd.DataFrame({"packets_per_sec": np.r_[rng.normal(200, 30, 300), rng.normal(600, 60, 185)],
                    "avg_packet_size": np.r_[rng.normal(500, 60, 300), rng.normal(900, 80, 185)],
                    "unique_ports": rng.poisson(4, n)})
attack = pd.DataFrame({"packets_per_sec": rng.uniform(1500, 3000, 15),
                       "avg_packet_size": rng.uniform(40, 120, 15),
                       "unique_ports": rng.integers(80, 400, 15)})
save(combine(net, attack), "network_traffic")

# 3. Manufacturing quality control: sensor readings with drifting defects.
n = 290
qc = pd.DataFrame({"temperature_c": rng.normal(75, 2, n),
                   "pressure_kpa": rng.normal(101, 1.5, n),
                   "vibration_mm_s": rng.normal(2.0, 0.3, n)})
defect = pd.DataFrame({"temperature_c": rng.normal(88, 3, 10),
                       "pressure_kpa": rng.normal(94, 2, 10),
                       "vibration_mm_s": rng.normal(4.5, 0.6, 10)})
save(combine(qc, defect), "quality_control")
