"""Print v2 evaluation: held-out metrics, FAR, threshold sweep, geometry,
power/cost. All synthetic — see README honest limits."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from silent_guard import (Perimeter, estimate_cost, estimate_power, evaluate,
                          false_alarm_rate, threshold_sweep)

if __name__ == "__main__":
    site = Perimeter()
    print(json.dumps({
        "held_out_seed_2027": evaluate(1500, seed=2027),
        "false_alarm_rate": false_alarm_rate(200, seed=99),
        "threshold_sweep": threshold_sweep(),
        "geometry": site.coverage(),
        "power": estimate_power(len(site.sensors)),
        "cost": estimate_cost(len(site.sensors)),
    }, indent=1, default=str))
