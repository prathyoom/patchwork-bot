import type { CSSProperties } from "react";

import type { Patch } from "../types";

const PATCH_COLORS = [
  "#ef6a67",
  "#f3a83b",
  "#e8cf55",
  "#70b77e",
  "#4da6a8",
  "#5b8fd9",
  "#8d71c7",
  "#d66fa5",
];

type MarketProps = {
  patches: Patch[];
  selected: number | null;
  buttons: number;
  disabled: boolean;
  onSelect: (slot: number) => void;
};

type PatchCardProps = {
  patch: Patch;
  isSelected: boolean;
  disabled: boolean;
  onSelect: (slot: number) => void;
};

function PatchCard({ patch, isSelected, disabled, onSelect }: PatchCardProps) {
  const cardClassName = `patch-card ${isSelected ? "selected" : ""}`;
  const style = {
    "--patch-color": PATCH_COLORS[patch.patchId % PATCH_COLORS.length],
  } as CSSProperties;

  return (
    <button
      className={cardClassName}
      disabled={disabled}
      onClick={() => onSelect(patch.slot)}
      style={style}
      type="button"
    >
      <div className="patch-card-top">
        <span className="slot">0{patch.slot}</span>
        <span className="patch-name">{patch.name}</span>
        <span className="cost">{patch.cost} ◉</span>
      </div>
      <div className="mini-shape">
        {patch.canonicalShape.map((shapeRow, rowIndex) => (
          <div key={rowIndex}>
            {[...shapeRow].map((cell, columnIndex) => (
              <i className={cell === "#" ? "on" : "off"} key={columnIndex} />
            ))}
          </div>
        ))}
      </div>
      <div className="patch-meta">
        <span>⌁ {patch.time} time</span>
        <span>↗ +{patch.income}</span>
        <span>{patch.area} squares</span>
      </div>
    </button>
  );
}

export function Market({
  patches,
  selected,
  buttons,
  disabled,
  onSelect,
}: MarketProps) {
  return (
    <section className="panel market-panel">
      <div className="section-kicker">THE PATCH CIRCLE</div>
      <h2>Choose a patch</h2>
      <div className="market-grid">
        {patches.map((patch) => (
          <PatchCard
            disabled={disabled || patch.cost > buttons}
            isSelected={selected === patch.slot}
            key={patch.slot}
            onSelect={onSelect}
            patch={patch}
          />
        ))}
      </div>
    </section>
  );
}
