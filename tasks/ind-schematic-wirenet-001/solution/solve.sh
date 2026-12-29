#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat <<'ANSWER' > "$workspace/answer.json"
{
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
          "path_length_px": 297.8
        },
        {
          "source": "P3",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 551.7
        },
        {
          "source": "P5",
          "target": "P8",
          "crossover_count": 8,
          "path_length_px": 1478.2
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
          "path_length_px": 344.3
        },
        {
          "source": "P1",
          "target": "P4",
          "crossover_count": 1,
          "path_length_px": 167.6
        },
        {
          "source": "P2",
          "target": "P5",
          "crossover_count": 7,
          "path_length_px": 762.2
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 2,
          "path_length_px": 266.2
        },
        {
          "source": "P7",
          "target": "P8",
          "crossover_count": 7,
          "path_length_px": 746.9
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
          "path_length_px": 1357.8
        },
        {
          "source": "P2",
          "target": "P7",
          "crossover_count": 5,
          "path_length_px": 847.8
        },
        {
          "source": "P3",
          "target": "P8",
          "crossover_count": 2,
          "path_length_px": 254.6
        },
        {
          "source": "P5",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 635.9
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
          "path_length_px": 588.1
        },
        {
          "source": "P2",
          "target": "P3",
          "crossover_count": 4,
          "path_length_px": 718.9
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
          "path_length_px": 588.9
        },
        {
          "source": "P3",
          "target": "P6",
          "crossover_count": 0,
          "path_length_px": 507.3
        },
        {
          "source": "P4",
          "target": "P8",
          "crossover_count": 2,
          "path_length_px": 761.5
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
          "path_length_px": 653.1
        },
        {
          "source": "P2",
          "target": "P4",
          "crossover_count": 6,
          "path_length_px": 923.1
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 11,
          "path_length_px": 1459.8
        },
        {
          "source": "P6",
          "target": "P7",
          "crossover_count": 7,
          "path_length_px": 1026.8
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
          "path_length_px": 838.4
        },
        {
          "source": "P4",
          "target": "P8",
          "crossover_count": 8,
          "path_length_px": 728.3
        },
        {
          "source": "P5",
          "target": "P6",
          "crossover_count": 3,
          "path_length_px": 466.1
        },
        {
          "source": "P5",
          "target": "P7",
          "crossover_count": 9,
          "path_length_px": 987.9
        },
        {
          "source": "P6",
          "target": "P7",
          "crossover_count": 8,
          "path_length_px": 652.3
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
          "path_length_px": 1102.3
        },
        {
          "source": "P2",
          "target": "P6",
          "crossover_count": 2,
          "path_length_px": 1052.3
        },
        {
          "source": "P3",
          "target": "P4",
          "crossover_count": 3,
          "path_length_px": 2381.2
        },
        {
          "source": "P7",
          "target": "P8",
          "crossover_count": 12,
          "path_length_px": 812.8
        }
      ]
    }
  }
}
ANSWER
