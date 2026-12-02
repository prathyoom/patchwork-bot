import { useMemo, useState } from "react";

import { createGame, submitAction } from "./api";
import { Board } from "./components/Board";
import { GameLog } from "./components/GameLog";
import { Market } from "./components/Market";
import { PlacementControls } from "./components/PlacementControls";
import { orientShape } from "./components/PatchShape";
import { TimeTrack } from "./components/TimeTrack";
import { UpcomingPatches } from "./components/UpcomingPatches";
import { displayPlayerNumber } from "./player";
import type { Action, Cell, CreateGame, GameState, Opponent } from "./types";

type SetupProps = {
  onStart: (settings: CreateGame) => void;
};

function getOccupiedCells(rows: string[]): Cell[] {
  const occupiedCells: Cell[] = [];

  rows.forEach((row, rowIndex) => {
    [...row].forEach((value, columnIndex) => {
      if (value === "#") {
        occupiedCells.push({ x: columnIndex, y: rowIndex });
      }
    });
  });

  return occupiedCells;
}

function getErrorMessage(error: unknown, fallbackMessage: string): string {
  return error instanceof Error ? error.message : fallbackMessage;
}

function Setup({ onStart }: SetupProps) {
  const [humanPlayer, setHumanPlayer] = useState<0 | 1>(0);
  const [opponent, setOpponent] = useState<Opponent>("genetic");
  const [seed, setSeed] = useState("7");
  const [shuffle, setShuffle] = useState(false);

  function startGame() {
    onStart({
      humanPlayer,
      opponent,
      seed: seed.trim() === "" ? null : Number(seed),
      shufflePatches: shuffle,
    });
  }

  return (
    <main className="setup-page">
      <div className="brand-mark">
        PATCHWORK <span>TABLE</span>
      </div>
      <div className="setup-card">
        <div className="section-kicker">A QUIET GAME OF TILES & TIME</div>
        <h1>
          Build your quilt.
          <br />
          <em>Mind the clock.</em>
        </h1>
        <p className="lead">
          Play a tactile game of Patchwork against a seeded opponent. Click your
          way through every legal move.
        </p>
        <div className="setup-fields">
          <label>
            Your seat
            <select
              onChange={(event) =>
                setHumanPlayer(Number(event.target.value) as 0 | 1)
              }
              value={humanPlayer}
            >
              <option value={0}>Player 1 · You open</option>
              <option value={1}>Player 2 · Opponent opens</option>
            </select>
          </label>
          <label>
            Opponent agent
            <select
              onChange={(event) =>
                setOpponent(event.target.value as Opponent)
              }
              value={opponent}
            >
              <option value="genetic">Genetic heuristic · tuned champion</option>
              <option value="geometry_mcts">MCTS · geometry value</option>
              <option value="mcts">MCTS elite · balanced search</option>
              <option value="random">Seeded random</option>
            </select>
          </label>
          <label>
            Game seed
            <input
              inputMode="numeric"
              onChange={(event) => setSeed(event.target.value)}
              value={seed}
            />
          </label>
          <label className="check-label">
            <input
              checked={shuffle}
              onChange={(event) => setShuffle(event.target.checked)}
              type="checkbox"
            />
            Shuffle the patch circle
          </label>
        </div>
        <button className="start-button" onClick={startGame} type="button">
          Start a game <span>→</span>
        </button>
      </div>
      <p className="setup-foot">
        A local validation table for the Patchwork RL environment.
      </p>
    </main>
  );
}

function App() {
  const [game, setGame] = useState<GameState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedSlot, setSelectedSlot] = useState<number | null>(null);
  const [orientation, setOrientation] = useState(0);
  const [referenceTile, setReferenceTile] = useState<Cell | null>(null);
  const [hover, setHover] = useState<Cell | null>(null);

  const activeHuman = Boolean(
    game && game.activePlayer === game.humanPlayer && !game.terminal,
  );
  const selectedPatch =
    game?.market.find((patch) => patch.slot === selectedSlot) ?? null;
  const legalAnchors = useMemo(() => {
    if (!game || selectedSlot === null) {
      return [];
    }

    const selectedPatchActions = game.legalActions.buy.find(
      (buyGroup) => buyGroup.marketOffset === selectedSlot - 1,
    );

    return selectedPatchActions?.orientations[String(orientation)] ?? [];
  }, [game, orientation, selectedSlot]);
  const legalCells = useMemo(() => {
    if (!referenceTile) {
      return [];
    }

    return legalAnchors.map((cell) => ({
      x: cell.x + referenceTile.x,
      y: cell.y + referenceTile.y,
    }));
  }, [legalAnchors, referenceTile]);
  const previewCells = useMemo(() => {
    if (!hover || !selectedPatch || !referenceTile) {
      return [];
    }

    return getOccupiedCells(
      orientShape(selectedPatch.canonicalShape, orientation),
    ).map((cell) => ({
      x: cell.x + hover.x - referenceTile.x,
      y: cell.y + hover.y - referenceTile.y,
    }));
  }, [hover, orientation, referenceTile, selectedPatch]);

  function handleOrientation(value: number) {
    setOrientation(value);
    setReferenceTile(
      getOccupiedCells(
        orientShape(selectedPatch?.canonicalShape ?? [], value),
      )[0] ?? null,
    );
    setHover(null);
  }

  function handleBoardHover(cell: Cell | null) {
    if (!cell || selectedSlot === null) {
      setHover(null);
      return;
    }

    const isLegalAnchor = legalCells.some(
      (legalCell) => legalCell.x === cell.x && legalCell.y === cell.y,
    );
    setHover(isLegalAnchor ? cell : null);
  }

  async function start(settings: CreateGame) {
    setLoading(true);
    setError(null);

    try {
      setGame(await createGame(settings));
    } catch (error) {
      setError(getErrorMessage(error, "Unable to start game"));
    } finally {
      setLoading(false);
    }
  }

  async function move(action: Action) {
    if (!game || loading) {
      return;
    }

    setLoading(true);
    setError(null);

    try {
      setGame(await submitAction(game.gameId, action));
      setSelectedSlot(null);
      setReferenceTile(null);
      setHover(null);
    } catch (error) {
      setError(getErrorMessage(error, "That move could not be played"));
    } finally {
      setLoading(false);
    }
  }

  function selectPatch(slot: number) {
    const patch = game?.market.find((marketPatch) => marketPatch.slot === slot);
    setSelectedSlot(slot);
    setOrientation(0);
    setReferenceTile(getOccupiedCells(patch?.canonicalShape ?? [])[0] ?? null);
    setHover(null);
  }

  function handleBoardCellClick(x: number, y: number) {
    if (game?.phase === "special_placement") {
      void move({ type: "place_special", x, y });
      return;
    }

    if (selectedSlot !== null && referenceTile) {
      void move({
        type: "buy_patch",
        marketOffset: selectedSlot - 1,
        orientation,
        x: x - referenceTile.x,
        y: y - referenceTile.y,
      });
    }
  }

  if (!game) {
    return (
      <>
        <Setup onStart={start} />
        {loading && <div className="toast">Setting the table…</div>}
        {error && <div className="toast error">{error}</div>}
      </>
    );
  }

  const human = game.players[game.humanPlayer];
  const ai = game.players[1 - game.humanPlayer];
  const opponentLabel =
    game.opponent === "genetic"
      ? "Genetic heuristic"
      : game.opponent === "geometry_mcts"
        ? "MCTS · geometry value"
        : game.opponent === "mcts"
          ? "MCTS elite · balanced search"
          : "Random opponent";
  const isSpecialPlacement = game.phase === "special_placement";
  const boardLegalCells = isSpecialPlacement
    ? game.legalActions.placeSpecial
    : legalCells;
  const isMarketDisabled = !activeHuman || isSpecialPlacement || loading;
  const statusLabel = game.terminal
    ? "Game complete"
    : activeHuman
      ? "Your turn"
      : "Opponent is choosing";
  const waitingHeading = game.terminal
    ? game.winner === null
      ? "A draw."
      : `Player ${displayPlayerNumber(game.winner)} wins.`
    : "Your opponent is choosing…";
  const waitingMessage = game.terminal
    ? "A full quilt is a rare thing. See the breakdown on the left."
    : "Watch the move appear on the table, then it is your turn again.";

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-mark">
          PATCHWORK <span>TABLE</span>
        </div>
        <div className={`turn-pill ${activeHuman ? "your-turn" : "ai-turn"}`}>
          {statusLabel}
        </div>
        <button
          className="new-game"
          onClick={() => setGame(null)}
          type="button"
        >
          New game
        </button>
      </header>
      <div className="game-grid">
        <aside className="left-rail">
          <div className="player-identity human-id">
            <span className="avatar">Y</span>
            <div>
              <b>You · Player {displayPlayerNumber(human.id)}</b>
              <small>
                {game.activePlayer === human.id ? "Your turn" : "Watching"}
              </small>
            </div>
          </div>
          <Board
            interactive={activeHuman}
            legalCells={boardLegalCells}
            onCell={handleBoardCellClick}
            onHover={handleBoardHover}
            player={human}
            previewCells={previewCells}
          />
          <GameLog events={game.events} />
        </aside>
        <section className="center-column">
          <TimeTrack
            active={game.activePlayer}
            advancePreview={game.legalActions.advancePreview}
            players={[human, ai]}
          />
          {isSpecialPlacement && activeHuman && (
            <div className="special-banner">
              <span>✦</span>
              <div>
                <b>Place your special patch</b>
                <small>
                  Choose any highlighted empty square on your quilt.
                </small>
              </div>
            </div>
          )}
          <Market
            buttons={human.buttons}
            disabled={isMarketDisabled}
            onSelect={selectPatch}
            patches={game.market}
            selected={selectedSlot}
          />
          {activeHuman && !isSpecialPlacement ? (
            <PlacementControls
              advanceDisabled={!game.legalActions.advance}
              advancePreview={game.legalActions.advancePreview}
              disabled={loading}
              onAdvance={() => void move({ type: "advance" })}
              onCancel={() => {
                setSelectedSlot(null);
                setReferenceTile(null);
                setHover(null);
              }}
              onOrientation={handleOrientation}
              onReferenceTile={setReferenceTile}
              orientation={orientation}
              referenceTile={referenceTile}
              selected={selectedSlot}
              selectedShape={selectedPatch?.canonicalShape ?? null}
            />
          ) : (
            <div className="panel waiting-panel">
              <div className="section-kicker">
                {game.terminal ? "FINAL SCORE" : "TABLE TALK"}
              </div>
              <h2>{waitingHeading}</h2>
              <p>{waitingMessage}</p>
            </div>
          )}
        </section>
        <aside className="right-rail">
          <div className="player-identity ai-id">
            <div>
              <b>
                {opponentLabel} · Player {displayPlayerNumber(ai.id)}
              </b>
              <small>
                {game.activePlayer === ai.id ? "Taking a turn" : "Waiting"}
              </small>
            </div>
            <span className="avatar">P{displayPlayerNumber(ai.id)}</span>
          </div>
          <Board
            interactive={false}
            legalCells={[]}
            onCell={() => undefined}
            onHover={() => undefined}
            player={ai}
            previewCells={[]}
          />
          <section className="panel score-panel">
            <div className="section-kicker">SCORE PREVIEW</div>
            <div className="score-lines">
              {game.players.map((player) => (
                <div className="score-line" key={player.id}>
                  <span>Player {displayPlayerNumber(player.id)}</span>
                  <strong>{player.scorePreview}</strong>
                </div>
              ))}
            </div>
            {game.terminal && (
              <div className="breakdown">
                {game.scoreBreakdown.map((score, playerIndex) => (
                  <div key={playerIndex}>
                    <span>
                      P{displayPlayerNumber(playerIndex)}: {score.buttons} buttons
                    </span>
                    <span>{score.emptyPenalty} empty</span>
                    <span>+{score.bonus} bonus</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </aside>
      </div>
      <UpcomingPatches patches={game.upcomingPatches ?? []} />
      {error && <div className="toast error">{error}</div>}
      {loading && <div className="loading-bar" />}
    </main>
  );
}

export default App;
