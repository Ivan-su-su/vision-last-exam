#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat <<'ANSWER' > "$workspace/answer.json"
{
  "scores": {
    "score_01": {
      "tied_note_chains": [
        {
          "midi_pitch": 48,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 50,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 55,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 96
        },
        {
          "midi_pitch": 60,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 67,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 48
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 54
        },
        {
          "midi_pitch": 73,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 27
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 15
        }
      ],
      "accidental_carryover_pitches": [],
      "shared_stem_chord_count": 1
    },
    "score_02": {
      "tied_note_chains": [
        {
          "midi_pitch": 48,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 60,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 42
        },
        {
          "midi_pitch": 65,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 42
        },
        {
          "midi_pitch": 65,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 42
        }
      ],
      "accidental_carryover_pitches": [
        64,
        64,
        64,
        64,
        64
      ],
      "shared_stem_chord_count": 0
    },
    "score_03": {
      "tied_note_chains": [
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 96
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 120
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 120
        }
      ],
      "accidental_carryover_pitches": [
        73,
        73,
        73,
        73,
        73,
        73,
        73,
        73,
        73
      ],
      "shared_stem_chord_count": 51
    },
    "score_04": {
      "tied_note_chains": [
        {
          "midi_pitch": 64,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 64,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 30
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 54
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 72,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 73,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 73,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 30
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 76,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 76,
          "note_count": 3,
          "barlines_crossed": 1,
          "duration_ticks": 102
        },
        {
          "midi_pitch": 78,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        },
        {
          "midi_pitch": 79,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 79,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 27
        },
        {
          "midi_pitch": 83,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 18
        }
      ],
      "accidental_carryover_pitches": [
        46,
        68
      ],
      "shared_stem_chord_count": 0
    },
    "score_05": {
      "tied_note_chains": [
        {
          "midi_pitch": 57,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 57,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 57,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 72
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 74,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 60
        },
        {
          "midi_pitch": 85,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        }
      ],
      "accidental_carryover_pitches": [
        82
      ],
      "shared_stem_chord_count": 22
    },
    "score_06": {
      "tied_note_chains": [
        {
          "midi_pitch": 67,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 69,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        }
      ],
      "accidental_carryover_pitches": [],
      "shared_stem_chord_count": 38
    },
    "score_07": {
      "tied_note_chains": [
        {
          "midi_pitch": 56,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 56
        },
        {
          "midi_pitch": 56,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 56
        },
        {
          "midi_pitch": 59,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        }
      ],
      "accidental_carryover_pitches": [
        41,
        53,
        56,
        56,
        56,
        56,
        58,
        58,
        58,
        58,
        65,
        65,
        68,
        68
      ],
      "shared_stem_chord_count": 0
    },
    "score_08": {
      "tied_note_chains": [
        {
          "midi_pitch": 37,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 61,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 76,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 76,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 78,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 78,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 48
        },
        {
          "midi_pitch": 80,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 80,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 83,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 92,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 48
        }
      ],
      "accidental_carryover_pitches": [
        56,
        56
      ],
      "shared_stem_chord_count": 37
    },
    "score_09": {
      "tied_note_chains": [
        {
          "midi_pitch": 66,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 71,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 30
        },
        {
          "midi_pitch": 78,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 81,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 30
        },
        {
          "midi_pitch": 83,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 24
        },
        {
          "midi_pitch": 83,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 84
        },
        {
          "midi_pitch": 93,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 72
        }
      ],
      "accidental_carryover_pitches": [
        63,
        63,
        65,
        70,
        70,
        77,
        77,
        77,
        77,
        77,
        77,
        77,
        89,
        89,
        89
      ],
      "shared_stem_chord_count": 0
    },
    "score_10": {
      "tied_note_chains": [
        {
          "midi_pitch": 54,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 180
        },
        {
          "midi_pitch": 55,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 132
        },
        {
          "midi_pitch": 58,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 144
        },
        {
          "midi_pitch": 58,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 180
        },
        {
          "midi_pitch": 60,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 180
        },
        {
          "midi_pitch": 62,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 144
        },
        {
          "midi_pitch": 70,
          "note_count": 2,
          "barlines_crossed": 1,
          "duration_ticks": 108
        },
        {
          "midi_pitch": 70,
          "note_count": 5,
          "barlines_crossed": 4,
          "duration_ticks": 324
        },
        {
          "midi_pitch": 72,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 180
        }
      ],
      "accidental_carryover_pitches": [
        64
      ],
      "shared_stem_chord_count": 0
    }
  }
}
ANSWER
