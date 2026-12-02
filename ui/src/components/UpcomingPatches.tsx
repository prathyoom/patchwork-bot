import type { CSSProperties } from "react";

import type { Patch } from "../types";

type UpcomingPatchesProps = {
  patches: Patch[];
};

const FABRIC_COLORS = [
  "#ef6a67",
  "#f3a83b",
  "#e8cf55",
  "#70b77e",
  "#4da6a8",
  "#5b8fd9",
  "#8d71c7",
  "#d66fa5",
];

function patchStyle(patchId: number): CSSProperties {
  return {
    "--patch-color": FABRIC_COLORS[patchId % FABRIC_COLORS.length],
  } as CSSProperties;
}

function MiniPatch({ patch }: { patch: Patch }) {
  return (
    <li className="upcoming-patch" style={patchStyle(patch.patchId)}>
      <div className="upcoming-order">
        <span>Next {patch.slot - 3}</span>
        <b>{patch.cost} ◉</b>
      </div>
      <div className="queue-shape" aria-hidden="true">
        {patch.canonicalShape.map((row, rowIndex) => (
          <div key={rowIndex}>
            {[...row].map((cell, columnIndex) => (
              <i className={cell === "#" ? "on" : "off"} key={columnIndex} />
            ))}
          </div>
        ))}
      </div>
      <strong title={patch.name}>{patch.name}</strong>
      <small>
        {patch.time} time · +{patch.income} income
      </small>
    </li>
  );
}

export function UpcomingPatches({ patches }: UpcomingPatchesProps) {
  return (
    <section className="panel upcoming-panel">
      <div className="upcoming-heading">
        <div>
          <div className="section-kicker">AROUND THE PATCH CIRCLE</div>
          <h2>Coming up</h2>
        </div>
        <span>{patches.length} patches beyond the current choices</span>
      </div>
      {patches.length ? (
        <ol className="upcoming-list" aria-label="Upcoming patches in order">
          {patches.map((patch) => (
            <MiniPatch key={patch.patchId} patch={patch} />
          ))}
        </ol>
      ) : (
        <p className="muted">Every remaining patch is available now.</p>
      )}
    </section>
  );
}
