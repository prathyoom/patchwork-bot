import type { Event } from "../types";

const RECENT_EVENT_COUNT = 8;

type GameLogProps = {
  events: Event[];
};

export function GameLog({ events }: GameLogProps) {
  const recentEvents = events.slice(-RECENT_EVENT_COUNT).reverse();

  return (
    <section className="panel log-panel">
      <div className="section-kicker">TABLE TALK</div>
      <h2>Game log</h2>
      <div className="log-list">
        {recentEvents.length === 0 ? (
          <p className="muted">Your first move starts the log.</p>
        ) : (
          recentEvents.map((event, eventIndex) => (
            <div
              className={`log-entry ${event.source}`}
              key={`${event.actor}-${eventIndex}-${event.message}`}
            >
              <span className="log-dot" />
              <span>{event.message}</span>
            </div>
          ))
        )}
      </div>
    </section>
  );
}
