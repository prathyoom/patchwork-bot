import type { AdvancePreview, Cell } from "../types";
import { PatchShape } from "./PatchShape";

type PlacementControlsProps = {
  selected: number | null;
  selectedShape: string[] | null;
  orientation: number;
  referenceTile: Cell | null;
  advancePreview: AdvancePreview | null;
  disabled: boolean;
  onOrientation: (value: number) => void;
  onReferenceTile: (tile: Cell) => void;
  onCancel: () => void;
  onAdvance: () => void;
  advanceDisabled: boolean;
};

function rotateOrientation(orientation: number, direction: -1 | 1) {
  const flipOffset = orientation >= 4 ? 4 : 0;
  const rotation = ((orientation % 4) + direction + 4) % 4;

  return flipOffset + rotation;
}

function flipOrientation(orientation: number) {
  const rotation = orientation % 4;
  const mirroredRotation = (4 - rotation) % 4;

  return orientation < 4 ? 4 + mirroredRotation : mirroredRotation;
}

export function PlacementControls({
  selected,
  selectedShape,
  orientation,
  referenceTile,
  advancePreview,
  disabled,
  onOrientation,
  onReferenceTile,
  onCancel,
  onAdvance,
  advanceDisabled,
}: PlacementControlsProps) {
  const hasSelectedPatch = selected !== null;
  const selectedPatchHeading = `Patch 0${selected} selected`;

  return (
    <section className="panel controls-panel">
      <div className="section-kicker">YOUR MOVE</div>
      <h2>
        {hasSelectedPatch ? selectedPatchHeading : "Select a patch or advance"}
      </h2>
      {hasSelectedPatch ? (
        <>
          <div className="orientation-preview">
            <PatchShape
              onTileSelect={onReferenceTile}
              orientation={orientation}
              selectedTile={referenceTile}
              shape={selectedShape ?? []}
            />
            <span>
              <b>1. Pick a reference tile</b>
              <br />
              The outlined tile maps to your board click.
            </span>
          </div>
          <div className="orientation-row">
            <button
              disabled={disabled}
              onClick={() => onOrientation(rotateOrientation(orientation, -1))}
              type="button"
            >
              ↶
            </button>
            <span>Rotate or flip the preview</span>
            <button
              disabled={disabled}
              onClick={() => onOrientation(rotateOrientation(orientation, 1))}
              type="button"
            >
              ↷
            </button>
            <button
              disabled={disabled}
              onClick={() => onOrientation(flipOrientation(orientation))}
              type="button"
            >
              ⇄ flip
            </button>
          </div>
          <p className="hint">
            <b>2. Click a dot on your highlighted quilt.</b> The outlined patch
            tile will land exactly on that board square.
          </p>
          <button className="quiet-button" onClick={onCancel} type="button">
            Cancel selection
          </button>
        </>
      ) : (
        <>
          <button
            className="advance-button"
            disabled={disabled || advanceDisabled}
            onClick={onAdvance}
            type="button"
          >
            Advance ahead <span>→</span>
          </button>
          {advancePreview && (
            <div className="advance-preview">
              <b>Token lands on {advancePreview.toTime}</b>
              <span>
                from {advancePreview.fromTime} · {advancePreview.steps} spaces ·
                +{advancePreview.steps} buttons
              </span>
              {advancePreview.crossedIncome.length > 0 && (
                <em>
                  Crosses income marker
                  {advancePreview.crossedIncome.length > 1 ? "s" : ""}:{" "}
                  {advancePreview.crossedIncome.join(", ")}
                </em>
              )}
              {advancePreview.crossedSpecial.length > 0 && (
                <em>
                  Claims special patch marker
                  {advancePreview.crossedSpecial.length > 1 ? "s" : ""}
                </em>
              )}
            </div>
          )}
          <p className="hint">
            Move just past the other token. The preview shows exactly where you
            will land and what you cross.
          </p>
        </>
      )}
    </section>
  );
}
