export type Phase = "normal" | "special_placement" | "terminal";

export type Player = {
  id: number;
  role: "human" | "ai";
  board: number[][];
  buttons: number;
  income: number;
  time: number;
  scorePreview: number;
};

export type Patch = {
  slot: number;
  patchId: number;
  name: string;
  cost: number;
  time: number;
  income: number;
  area: number;
  canonicalShape: string[];
  orientations: number[];
};

export type Cell = {
  x: number;
  y: number;
};

export type BuyGroup = {
  marketOffset: number;
  orientations: Record<string, Cell[]>;
};

export type AdvancePreview = {
  fromTime: number;
  toTime: number;
  steps: number;
  crossedIncome: number[];
  crossedSpecial: number[];
};

export type LegalActions = {
  advance: boolean;
  advancePreview: AdvancePreview | null;
  buy: BuyGroup[];
  placeSpecial: Cell[];
};

export type Event = {
  actor: number;
  source: "human" | "ai";
  type: string;
  message: string;
  [key: string]: unknown;
};

export type ScoreBreakdown = {
  buttons: number;
  emptyPenalty: number;
  bonus: number;
  total: number;
};
export type GameState = {
  gameId: string;
  opponent: Opponent;
  phase: Phase;
  activePlayer: number;
  humanPlayer: number;
  turnCount: number;
  players: Player[];
  market: Patch[];
  upcomingPatches: Patch[];
  remainingPatchCount: number;
  specialPatches: { index: number; claimed: boolean }[];
  bonusOwner: number | null;
  legalActions: LegalActions;
  events: Event[];
  terminal: boolean;
  scores: number[] | null;
  scoreBreakdown: ScoreBreakdown[];
  winner: number | null;
};

export type Opponent = "random" | "genetic" | "mcts" | "geometry_mcts";

export type CreateGame = {
  humanPlayer: 0 | 1;
  opponent: Opponent;
  seed: number | null;
  shufflePatches: boolean;
};
export type Action =
  | { type: "advance" }
  | {
      type: "buy_patch";
      marketOffset: number;
      orientation: number;
      x: number;
      y: number;
    }
  | { type: "place_special"; x: number; y: number };
