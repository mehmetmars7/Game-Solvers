// Preset 2-player games. U1 and U2 are equal-shape integer matrices.
window.GAME_PRESETS = [
  {
    name: "Prisoner's Dilemma",
    rowLabels: ["Cooperate", "Defect"],
    colLabels: ["Cooperate", "Defect"],
    U1: [[2, 4], [1, 3]],
    U2: [[2, 1], [4, 3]],
  },
  {
    name: "Chicken",
    rowLabels: ["Swerve", "Straight"],
    colLabels: ["Swerve", "Straight"],
    U1: [[3, 2], [4, 1]],
    U2: [[3, 4], [2, 1]],
  },
  {
    name: "3x3",
    rowLabels: ["Top", "Middle", "Bottom"],
    colLabels: ["Left", "Center", "Right"],
    U1: [[100, 100, 0], [105, 95, 0], [0, 210, 5]],
    U2: [[100, 105, 0], [100, 95, 210], [0, 0, 5]],
  },
  {
    name: "Stag Hunt",
    rowLabels: ["Stag", "Hare"],
    colLabels: ["Stag", "Hare"],
    U1: [[4, 1], [2, 3]],
    U2: [[4, 2], [1, 3]],
  },
  {
    name: "Battle of the Sexes",
    rowLabels: ["Opera", "Football"],
    colLabels: ["Opera", "Football"],
    U1: [[2, 0], [0, 1]],
    U2: [[1, 0], [0, 2]],
  },
  {
    name: "Matching Pennies",
    rowLabels: ["Heads", "Tails"],
    colLabels: ["Heads", "Tails"],
    U1: [[1, -1], [-1, 1]],
    U2: [[-1, 1], [1, -1]],
  },
  {
    name: "Harsanyi",
    rowLabels: ["x", "y"],
    colLabels: ["x", "y"],
    U1: [[3, 0], [1, 2]],
    U2: [[1, 2], [4, 0]],
  },
];

window.GAME_NPLAYER_PRESETS = [
  {
    name: "Coordination",
    players: ["Player 1", "Player 2", "Player 3"],
    actions: [
      ["A1_0", "A1_1"],
      ["A2_0", "A2_1"],
      ["A3_0", "A3_1"],
    ],
    action_sizes: [2, 2, 2],
    flat_payoffs: [
      [2, 0, 0, 0, 0, 0, 0, 2],
      [2, 0, 0, 0, 0, 0, 0, 2],
      [2, 0, 0, 0, 0, 0, 0, 2],
    ],
  },
  {
    name: "Game 1",
    players: ["Player 1", "Player 2", "Player 3"],
    actions: [
      ["x", "y"],
      ["A", "B"],
      ["Table 1", "Table 2"],
    ],
    action_sizes: [2, 2, 2],
    flat_payoffs: [
      [2, 2, 0, 0, 0, 1, 0, 1],
      [1, 1, 2, 0, 0, 0, 2, 0],
      [0, 0, 1, 0, 0, 2, 1, 2],
    ],
  },
  {
    name: "Game 2",
    players: ["Player 1", "Player 2", "Player 3"],
    actions: [
      ["A1_0", "A1_1"],
      ["A2_0", "A2_1"],
      ["A3_0", "A3_1"],
    ],
    action_sizes: [2, 2, 2],
    flat_payoffs: [
      [4, 0, 0, 1, 3, 1, 3, 0],
      [3, 1, 2, 3, 1, 3, 4, 2],
      [0, 2, 4, 2, 4, 1, 1, 4],
    ],
  },
];
