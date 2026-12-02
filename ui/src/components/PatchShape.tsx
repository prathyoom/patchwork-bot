import type { CSSProperties } from "react";
import type { Cell } from "../types";

type PatchShapeProps = {
  shape: string[];
  orientation?: number;
  className?: string;
  selectedTile?: Cell | null;
  onTileSelect?: (tile: Cell) => void;
};

function flipRows(rows: string[][]): string[][] {
  return rows.map((row) => row.reverse());
}

function rotateClockwise(rows: string[][]): string[][] {
  const height = rows.length;
  const width = rows[0].length;

  return Array.from({ length: width }, (_, rowIndex) =>
    Array.from(
      { length: height },
      (_, columnIndex) => rows[height - 1 - columnIndex][rowIndex],
    ),
  );
}

export function orientShape(shape: string[], orientation: number): string[] {
  let rows = shape.map((row) => [...row]);

  if (orientation >= 4) {
    rows = flipRows(rows);
  }

  for (let turn = 0; turn < orientation % 4; turn++) {
    rows = rotateClockwise(rows);
  }

  return rows.map((row) => row.join(""));
}

export function PatchShape({
  shape,
  orientation = 0,
  className = "",
  selectedTile = null,
  onTileSelect,
}: PatchShapeProps) {
  const rows = orientShape(shape, orientation);
  const style = { "--shape-width": rows[0]?.length ?? 1 } as CSSProperties;

  return (
    <div className={`patch-shape ${className}`} style={style}>
      {rows.map((row, rowIndex) => (
        <div className="patch-shape-row" key={rowIndex}>
          {[...row].map((cell, columnIndex) => {
            const isTile = cell === "#";
            const isSelected =
              isTile &&
              selectedTile?.x === columnIndex &&
              selectedTile.y === rowIndex;
            const className = [
              isTile ? "on" : "off",
              isSelected ? "reference" : "",
              onTileSelect && isTile ? "selectable" : "",
            ]
              .filter(Boolean)
              .join(" ");

            return onTileSelect && isTile ? (
              <button
                aria-label={`Use patch tile column ${columnIndex + 1}, row ${rowIndex + 1} as the board reference`}
                aria-pressed={isSelected}
                className={className}
                key={columnIndex}
                onClick={() => onTileSelect({ x: columnIndex, y: rowIndex })}
                type="button"
              />
            ) : (
              <i className={className} key={columnIndex} />
            );
          })}
        </div>
      ))}
    </div>
  );
}
