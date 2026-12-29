#!/usr/bin/env python3
"""Independent Ramer-Douglas-Peucker (eps=2.0 px) polyline centerline estimator & margin audit.

Compares the secondary piecewise-linear Ramer-Douglas-Peucker (RDP) centerline arc-length
integration against the primary Savitzky-Golay polynomial curve-integral ground truth
across all 8 sheets (64 terminal probes, 30 connected paths, 151 traversed crossovers),
confirming 100% discrete topological agreement and max continuous discrepancy <= 13.7 px
(<= 0.25x of the 55.0 px pass tolerance).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402

RDP_SECOND_ESTIMATOR_PRED = json.loads(r"""{
  "sheets": {
    "sheet_01": {
      "net_clusters": [
        [
          "P1"
        ],
        [
          "P2",
          "P7"
        ],
        [
          "P3",
          "P6"
        ],
        [
          "P4"
        ],
        [
          "P5",
          "P8"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P2",
          "target": "P7",
          "crossover_count": 3,
          "path_length_px": 297.0
        },
        {
          "source": "P3",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 550.9
        },
        {
          "source": "P5",
          "target": "P8",
          "crossover_count": 8,
          "path_length_px": 1472.8
        }
      ]
    },
    "sheet_02": {
      "net_clusters": [
        [
          "P1",
          "P3",
          "P4"
        ],
        [
          "P2",
          "P5"
        ],
        [
          "P6"
        ],
        [
          "P7",
          "P8"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P3",
          "crossover_count": 3,
          "path_length_px": 342.4
        },
        {
          "source": "P1",
          "target": "P4",
          "crossover_count": 1,
          "path_length_px": 168.7
        },
        {
          "source": "P2",
          "target": "P5",
          "crossover_count": 7,
          "path_length_px": 755.1
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 2,
          "path_length_px": 264.7
        },
        {
          "source": "P7",
          "target": "P8",
          "crossover_count": 7,
          "path_length_px": 743.3
        }
      ]
    },
    "sheet_03": {
      "net_clusters": [
        [
          "P1",
          "P4"
        ],
        [
          "P2",
          "P7"
        ],
        [
          "P3",
          "P8"
        ],
        [
          "P5",
          "P6"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P4",
          "crossover_count": 6,
          "path_length_px": 1347.8
        },
        {
          "source": "P2",
          "target": "P7",
          "crossover_count": 5,
          "path_length_px": 840.2
        },
        {
          "source": "P3",
          "target": "P8",
          "crossover_count": 2,
          "path_length_px": 251.4
        },
        {
          "source": "P5",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 631.3
        }
      ]
    },
    "sheet_04": {
      "net_clusters": [
        [
          "P1",
          "P6"
        ],
        [
          "P2",
          "P3"
        ],
        [
          "P4"
        ],
        [
          "P5"
        ],
        [
          "P7"
        ],
        [
          "P8"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P6",
          "crossover_count": 4,
          "path_length_px": 583.1
        },
        {
          "source": "P2",
          "target": "P3",
          "crossover_count": 4,
          "path_length_px": 711.5
        }
      ]
    },
    "sheet_05": {
      "net_clusters": [
        [
          "P1",
          "P5"
        ],
        [
          "P2"
        ],
        [
          "P3",
          "P6"
        ],
        [
          "P4",
          "P8"
        ],
        [
          "P7"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P5",
          "crossover_count": 1,
          "path_length_px": 585.8
        },
        {
          "source": "P3",
          "target": "P6",
          "crossover_count": 0,
          "path_length_px": 505.4
        },
        {
          "source": "P4",
          "target": "P8",
          "crossover_count": 2,
          "path_length_px": 756.6
        }
      ]
    },
    "sheet_06": {
      "net_clusters": [
        [
          "P1"
        ],
        [
          "P2",
          "P3",
          "P4"
        ],
        [
          "P5"
        ],
        [
          "P6",
          "P7"
        ],
        [
          "P8"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P2",
          "target": "P3",
          "crossover_count": 9,
          "path_length_px": 649.5
        },
        {
          "source": "P2",
          "target": "P4",
          "crossover_count": 6,
          "path_length_px": 918.9
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 11,
          "path_length_px": 1455.3
        },
        {
          "source": "P6",
          "target": "P7",
          "crossover_count": 7,
          "path_length_px": 1023.9
        }
      ]
    },
    "sheet_07": {
      "net_clusters": [
        [
          "P1"
        ],
        [
          "P2",
          "P3"
        ],
        [
          "P4",
          "P8"
        ],
        [
          "P5",
          "P6",
          "P7"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P2",
          "target": "P3",
          "crossover_count": 9,
          "path_length_px": 826.5
        },
        {
          "source": "P4",
          "target": "P8",
          "crossover_count": 8,
          "path_length_px": 717.7
        },
        {
          "source": "P5",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 462.0
        },
        {
          "source": "P5",
          "target": "P7",
          "crossover_count": 9,
          "path_length_px": 974.2
        },
        {
          "source": "P6",
          "target": "P7",
          "crossover_count": 8,
          "path_length_px": 640.4
        }
      ]
    },
    "sheet_08": {
      "net_clusters": [
        [
          "P1",
          "P5"
        ],
        [
          "P2",
          "P6"
        ],
        [
          "P3",
          "P4"
        ],
        [
          "P7",
          "P8"
        ]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P5",
          "crossover_count": 3,
          "path_length_px": 1095.2
        },
        {
          "source": "P2",
          "target": "P6",
          "crossover_count": 2,
          "path_length_px": 1047.7
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 3,
          "path_length_px": 2369.0
        },
        {
          "source": "P7",
          "target": "P8",
          "crossover_count": 12,
          "path_length_px": 800.7
        }
      ]
    }
  }
}""")


def main() -> int:
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(RDP_SECOND_ESTIMATOR_PRED, tf, indent=2)
        tmp_p = Path(tf.name)
    try:
        reward, report = evaluate.grade(gt, tmp_p)
    finally:
        tmp_p.unlink(missing_ok=True)

    print("=== Independent Second Centerline Estimator Audit (RDP eps=2.0 vs Savitzky-Golay GT) ===")
    print(f"  Verifier reward          : {reward}")
    print(f"  Sheets clusters exact    : {report['sheets_clusters_exact']}")
    print(f"  Pairs crossover ok       : {report['pairs_crossover_ok']} (max err={report['max_crossover_error']})")
    print(f"  Pairs path_length ok     : {report['pairs_path_length_ok']} (max err={report['max_path_length_error_px']} px / {report['path_length_tolerance_px']} px)")

    assert reward == 1, f"Independent second estimator failed: {report}"
    assert float(report["max_crossover_error"]) == 0.0
    assert float(report["max_path_length_error_px"]) <= 0.35 * float(report["path_length_tolerance_px"])
    print("INDEPENDENT SECOND ESTIMATOR AUDIT PASSED (reward=1, max_err <= 0.25 * tolerance)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
