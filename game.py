"""Game rules and the AI opponent."""

import random
from collections import Counter, defaultdict

from config import CLASS_NAMES

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}      # key beats value
COUNTER_MOVE = {loser: winner for winner, loser in BEATS.items()}      # move that beats key


def decide_winner(player: str, ai: str) -> str:
    """'player', 'ai' or 'draw'."""
    if player == ai:
        return "draw"
    return "player" if BEATS[player] == ai else "ai"


class AIOpponent:
    """AI opponent with two modes.

    random - picks rock / paper / scissors with equal chance (unbeatable in the long run, 1/3 each).
    smart  - learns your habits: it counts which move you usually play after each move
             (a first-order Markov chain), predicts your next move and plays the move that beats it.
             It keeps 20% randomness so it cannot be exploited easily.
    """

    def __init__(self, mode: str = "smart", explore: float = 0.2):
        self.mode, self.explore = mode, explore
        self.history: list[str] = []
        self.transitions: dict[str, Counter] = defaultdict(Counter)
        self.last_reason = ""

    def toggle_mode(self) -> str:
        self.mode = "random" if self.mode == "smart" else "smart"
        return self.mode

    def choose(self) -> str:
        if self.mode == "random" or len(self.history) < 3 or random.random() < self.explore:
            self.last_reason = "random"
            return random.choice(CLASS_NAMES)
        after_last = self.transitions[self.history[-1]]
        counts = after_last if after_last else Counter(self.history)
        predicted = counts.most_common(1)[0][0]
        self.last_reason = f"expects {predicted}"
        return COUNTER_MOVE[predicted]

    def observe(self, player_move: str) -> None:
        """Remember what the player actually played."""
        if self.history:
            self.transitions[self.history[-1]][player_move] += 1
        self.history.append(player_move)

    def reset(self):
        self.history.clear()
        self.transitions.clear()
