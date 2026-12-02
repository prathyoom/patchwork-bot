import type { Action, CreateGame, GameState } from "./types";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const payload = await response.json().catch(() => ({}));

  if (!response.ok) {
    const error = payload?.error;
    throw new Error(error?.message ?? `Request failed (${response.status})`);
  }
  return payload as T;
}

export function createGame(settings: CreateGame): Promise<GameState> {
  return request<GameState>("/api/games", {
    method: "POST",
    body: JSON.stringify(settings),
  });
}

export function submitAction(
  gameId: string,
  action: Action,
): Promise<GameState> {
  return request<GameState>(`/api/games/${gameId}/actions`, {
    method: "POST",
    body: JSON.stringify(action),
  });
}

export function deleteGame(gameId: string): Promise<{ deleted: boolean }> {
  return request(`/api/games/${gameId}`, { method: "DELETE" });
}
