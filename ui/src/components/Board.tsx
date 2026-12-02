import type { Cell, Player } from "../types";
import { displayPlayerNumber } from "../player";

const BOARD_SIZE = 9;

type BoardProps = {
  player: Player;
  interactive: boolean;
  legalCells: Cell[];
  previewCells: Cell[];
  onHover: (cell: Cell | null) => void;
  onCell: (x: number, y: number) => void;
};

function getCellKey(x: number, y: number) {
  return `${x}:${y}`;
}

function getBoardCellClassName(
  isOccupied: number,
  isLegal: boolean,
  isPreviewed: boolean,
) {
  return [
    "board-cell",
    isOccupied ? "filled" : "empty",
    isLegal ? "legal" : "",
    isPreviewed ? "preview" : "",
  ]
    .filter(Boolean)
    .join(" ");
}

export function Board({
  player,
  interactive,
  legalCells,
  previewCells,
  onHover,
  onCell,
}: BoardProps) {
  const legalCellKeys = new Set(legalCells.map(({ x, y }) => getCellKey(x, y)));
  const previewCellKeys = new Set(
    previewCells.map(({ x, y }) => getCellKey(x, y)),
  );

  return (
    <section
      className={`board-card ${player.role}`}
      aria-label={`${player.role} quilt board`}
    >
      <div className="board-heading">
        <strong>
          {player.role === "human" ? "Your quilt" : "Opponent's quilt"}
        </strong>
        <span>Player {displayPlayerNumber(player.id)}</span>
      </div>
      <div className="board-wrap">
        <div className="axis top">
          {Array.from({ length: BOARD_SIZE }, (_, columnIndex) => (
            <span key={columnIndex}>{columnIndex + 1}</span>
          ))}
        </div>
        <div className="axis left">
          {Array.from({ length: BOARD_SIZE }, (_, rowIndex) => (
            <span key={rowIndex}>{rowIndex + 1}</span>
          ))}
        </div>
        <div className="board-grid" onMouseLeave={() => onHover(null)}>
          {player.board.flatMap((row, rowIndex) =>
            row.map((isOccupied, columnIndex) => {
              const cellKey = getCellKey(columnIndex, rowIndex);
              const isLegal = legalCellKeys.has(cellKey);
              const isPreviewed = previewCellKeys.has(cellKey);

              return (
                <button
                  aria-label={`Column ${columnIndex + 1}, row ${rowIndex + 1}${isOccupied ? ", occupied" : ", empty"}`}
                  className={getBoardCellClassName(
                    isOccupied,
                    isLegal,
                    isPreviewed,
                  )}
                  disabled={!interactive || !isLegal}
                  key={cellKey}
                  onFocus={() => onHover({ x: columnIndex, y: rowIndex })}
                  onMouseEnter={() => onHover({ x: columnIndex, y: rowIndex })}
                  onClick={() => onCell(columnIndex, rowIndex)}
                  type="button"
                />
              );
            }),
          )}
        </div>
      </div>
      <div className="player-stats">
        <span>◉ {player.buttons} buttons</span>
        <span>↗ {player.income} income</span>
        <span>⌁ time {player.time}/53</span>
      </div>
    </section>
  );
}
