import { displayPlayerNumber } from "../player";

const TRACK_LENGTH = 54;
const INCOME_MARKERS = new Set([5, 11, 17, 23, 29, 35, 41, 47, 53]);
const SPECIAL_PATCH_MARKERS = new Set([20, 26, 32, 44, 50]);

type TrackPlayer = {
  id: number;
  time: number;
  role: string;
};

type AdvancePreview = {
  toTime: number;
  fromTime: number;
  steps: number;
};

type TimeTrackProps = {
  players: TrackPlayer[];
  active: number;
  advancePreview: AdvancePreview | null;
};

type TimeCellProps = {
  position: number;
  occupants: TrackPlayer[];
  activePlayer: number;
  isDestination: boolean;
};

function getTimeCellClassName(isDestination: boolean, hasOccupants: boolean) {
  return [
    "time-cell",
    isDestination ? "destination" : "",
    hasOccupants ? "occupied" : "",
  ]
    .filter(Boolean)
    .join(" ");
}

function getTimeCellLabel(position: number) {
  const incomeLabel = INCOME_MARKERS.has(position) ? ", income marker" : "";
  const specialPatchLabel = SPECIAL_PATCH_MARKERS.has(position)
    ? ", special patch marker"
    : "";

  return `Time position ${position}${incomeLabel}${specialPatchLabel}`;
}

function TimeCell({
  position,
  occupants,
  activePlayer,
  isDestination,
}: TimeCellProps) {
  const hasIncomeMarker = INCOME_MARKERS.has(position);
  const hasSpecialPatchMarker = SPECIAL_PATCH_MARKERS.has(position);

  return (
    <div
      aria-label={getTimeCellLabel(position)}
      className={getTimeCellClassName(isDestination, occupants.length > 0)}
      role="listitem"
    >
      <span className="time-number">{position}</span>
      {hasIncomeMarker && (
        <span className="time-income" title="Income marker">
          ↗
        </span>
      )}
      {hasSpecialPatchMarker && (
        <span className="time-special" title="Special 1x1 patch">
          ✦
        </span>
      )}
      <span className="time-tokens">
        {occupants.map((player) => (
          <b
            className={`token token-${player.id} ${activePlayer === player.id ? "active" : ""}`}
            key={player.id}
            title={`Player ${displayPlayerNumber(player.id)}: ${position}`}
          >
            {displayPlayerNumber(player.id)}
          </b>
        ))}
      </span>
    </div>
  );
}

export function TimeTrack({ players, active, advancePreview }: TimeTrackProps) {
  return (
    <section className="time-panel panel">
      <div className="section-kicker">THE TIME TRACK</div>
      <p className="track-caption">
        Each square is one time step. Tokens move left to right, then continue
        on the next row.
      </p>
      <div
        aria-label="Time track from position 0 to 53"
        className="time-grid"
        role="list"
      >
        {Array.from({ length: TRACK_LENGTH }, (_, position) => {
          const occupants = players.filter(
            (player) => player.time === position,
          );

          return (
            <TimeCell
              activePlayer={active}
              isDestination={advancePreview?.toTime === position}
              key={position}
              occupants={occupants}
              position={position}
            />
          );
        })}
      </div>
      {advancePreview && (
        <div className="track-callout">
          <b>Advance destination: {advancePreview.toTime}</b>
          <span>{advancePreview.steps} spaces beyond the other token</span>
        </div>
      )}
      <div className="track-legend">
        <span>
          <i className="dot human-dot" />
          Player {displayPlayerNumber(players[0].id)}
        </span>
        <span>
          <i className="dot ai-dot" />
          Player {displayPlayerNumber(players[1].id)}
        </span>
        <span>
          <i className="marker-key income-key" />
          income
        </span>
        <span>
          <i className="marker-key special-key" />
          special patch
        </span>
      </div>
    </section>
  );
}
